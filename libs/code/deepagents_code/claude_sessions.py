"""Import local Claude Code transcripts as dcode history, not runnable state."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid5

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from langchain_core.messages import BaseMessage
    from langchain_core.messages.tool import ToolCall


class ClaudeSessionError(Exception):
    """A Claude Code session could not be selected or imported."""


@dataclass(frozen=True)
class ClaudeSession:
    """A located Claude Code transcript and its original working directory."""

    path: Path
    cwd: Path
    title: str
    git_branch: str | None = None
    created_at: str | None = None

    @property
    def thread_id(self) -> str:
        """Use the same dcode thread on repeat imports, without overwriting it."""
        return str(uuid5(UUID("126ff7a8-a911-4504-be19-559fc78752c9"), self.path.stem))


def _object(value: object) -> dict[str, object]:
    return cast("dict[str, object]", value) if isinstance(value, dict) else {}


def _string(value: object) -> str:
    return value if isinstance(value, str) else ""


def _blocks(value: object) -> Iterator[dict[str, object]]:
    if isinstance(value, list):
        for item in value:
            if block := _object(item):
                yield block


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    return "\n".join(
        text
        for block in _blocks(value)
        if block.get("type") == "text" and (text := _string(block.get("text")))
    )


def _records(path: Path) -> Generator[dict[str, object]]:
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                value: object = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record := _object(value):
                yield record


def _session_id(value: str) -> str | None:
    try:
        return str(UUID(value))
    except ValueError:
        return None


def _transcripts(session_id: str | None) -> list[Path]:
    override = os.environ.get("CLAUDE_CONFIG_DIR")
    projects = (
        Path(override).expanduser() if override else Path.home() / ".claude"
    ) / "projects"
    return [
        path
        for path in projects.glob(f"*/{session_id or '*'}.jsonl")
        if _session_id(path.stem) == path.stem
        and not path.is_symlink()
        and not path.parent.is_symlink()
        and path.is_file()
    ]


def _describe(path: Path, *, full: bool = False) -> ClaudeSession | None:
    cwd = title = git_branch = created_at = ""
    records = _records(path)
    try:
        for record in records if full else islice(records, 100):
            if record.get("isSidechain") or record.get("type") not in {
                "user",
                "assistant",
            }:
                continue
            cwd = cwd or _string(record.get("cwd"))
            git_branch = git_branch or _string(record.get("gitBranch"))
            created_at = created_at or _string(record.get("timestamp"))
            if record.get("type") == "user":
                title = title or _user_text(record).strip()
            if cwd and title:
                break
    except OSError:
        return None
    finally:
        records.close()
    if cwd and Path(cwd).is_absolute():
        return ClaudeSession(
            path,
            Path(cwd),
            title or path.stem,
            git_branch=git_branch or None,
            created_at=created_at or None,
        )
    return None


def _content(record: dict[str, object]) -> object:
    return _object(record.get("message")).get("content")


def _user_text(record: dict[str, object]) -> str:
    if record.get("isMeta"):
        return ""
    content = _content(record)
    items = (
        [content]
        if isinstance(content, str)
        else [
            _string(block.get("text"))
            for block in _blocks(content)
            if block.get("type") == "text"
        ]
    )
    return "\n".join(text for item in items if (text := _user_block(item)))


def _user_block(item: str) -> str:
    prefix = item.lstrip()
    if prefix.startswith(("<command-name>", "<command-message>", "<command-args>")):
        name = re.search(r"<command-name>(/[^<>\s]+)</command-name>", prefix)
        args = re.search(r"<command-args>(.*?)</command-args>", prefix, re.DOTALL)
        if name and args and (argument := args[1].strip()):
            return f"{name[1]} {argument}"
        return ""
    if prefix.startswith(
        ("<local-command-stdout>", "<local-command-stderr>", "<local-command-caveat>")
    ):
        return ""
    return item if prefix else ""


def _chain(records: list[dict[str, object]]) -> list[dict[str, object]]:
    main = [record for record in records if not record.get("isSidechain")]
    entries = {uid: record for record in main if (uid := _string(record.get("uuid")))}
    tip = next(
        (
            record
            for record in reversed(main)
            if record.get("type") in {"user", "assistant"} and record.get("uuid")
        ),
        None,
    )
    if tip is None:
        return [record for record in main if not record.get("uuid")]
    active = set()
    while tip is not None and (uid := _string(tip.get("uuid"))) not in active:
        active.add(uid)
        tip = entries.get(_string(tip.get("parentUuid")))
    return [record for record in main if record.get("uuid") in active]


def _tool_results(
    records: list[dict[str, object]], active: list[dict[str, object]]
) -> dict[str, ToolMessage]:
    active_ids = {_string(record.get("uuid")) for record in active} - {""}
    results: dict[str, ToolMessage] = {}
    siblings = [
        record
        for record in records
        if not record.get("isSidechain")
        and _string(record.get("parentUuid")) in active_ids
    ]
    for record in [*active, *siblings]:
        if record.get("type") != "user":
            continue
        for block in _blocks(_content(record)):
            if block.get("type") != "tool_result" or not (
                call_id := _string(block.get("tool_use_id"))
            ):
                continue
            if call_id not in results:
                results[call_id] = ToolMessage(
                    _text(block.get("content")) or "[No text result in Claude Code]",
                    tool_call_id=call_id,
                    status="error" if block.get("is_error") else "success",
                )
    return results


def _assistant_messages(
    content: object, results: dict[str, ToolMessage]
) -> list[BaseMessage]:
    calls: list[ToolCall] = []
    for block in _blocks(content):
        if block.get("type") != "tool_use":
            continue
        name = _string(block.get("name"))
        call_id = _string(block.get("id"))
        if name and call_id in results and all(call["id"] != call_id for call in calls):
            calls.append(
                {"name": name, "id": call_id, "args": _object(block.get("input"))}
            )
    text = _text(content)
    if not text and not calls:
        return []
    return [
        AIMessage(text, tool_calls=calls),
        *(results.pop(call["id"]) for call in calls if call["id"] is not None),
    ]


def _history(records: list[dict[str, object]]) -> list[BaseMessage]:
    active = _chain(records)
    results = _tool_results(records, active)
    messages: list[BaseMessage] = []
    for record in active:
        content = _content(record)
        if (
            record.get("type") == "assistant"
            and _object(record.get("message")).get("model") != "<synthetic>"
        ):
            messages.extend(_assistant_messages(content, results))
        elif record.get("type") == "user" and (text := _user_text(record)):
            if record.get("isCompactSummary"):
                text = f"[Historical summary generated by Claude Code]\n{text}"
            messages.append(HumanMessage(text))
    return messages


def list_sessions() -> list[tuple[ClaudeSession, float]]:
    """Return readable local Claude Code transcripts with mtimes, newest first."""
    sessions: list[tuple[ClaudeSession, float]] = []
    for path in _transcripts(None):
        try:
            modified_at = path.stat().st_mtime
        except OSError:
            continue
        if session := _describe(path):
            sessions.append((session, modified_at))
    sessions.sort(key=lambda entry: (-entry[1], entry[0].path))
    return sessions


def select_session(session_id: str) -> ClaudeSession | None:
    """Resolve a Claude Code UUID or let the user select a recent transcript.

    Returns:
        The selected session, or `None` on cancellation.

    Raises:
        ClaudeSessionError: No matching or selectable session exists.
    """
    canonical_id = _session_id(session_id) if session_id else None
    if session_id and canonical_id is None:
        msg = "Expected a Claude Code session UUID."
        raise ClaudeSessionError(msg)
    if session_id:
        paths = _transcripts(canonical_id)
        if len(paths) == 1 and (session := _describe(paths[0], full=True)):
            return session
        msg = f"No unique readable Claude Code session found for {session_id}."
        raise ClaudeSessionError(msg)
    return _browse_sessions()


def _browse_sessions() -> ClaudeSession | None:
    from deepagents_code.tui.claude_thread_source import pick_claude_session

    sessions = list_sessions()
    if not sessions:
        msg = "No local Claude Code sessions found."
        raise ClaudeSessionError(msg)
    return pick_claude_session(sessions)


async def import_session(session: ClaudeSession, *, agent_name: str, cwd: str) -> str:
    """Seed a dcode thread without writing back to Claude Code or replaying tools.

    Returns:
        The dcode thread ID, including for an existing import.

    Raises:
        ClaudeSessionError: The transcript contains no supported history.
    """
    from deepagents_code.cost_tracking import _empty_cost_breakdown
    from deepagents_code.sessions import save_thread_seed, thread_exists

    thread_id = session.thread_id
    if not await thread_exists(thread_id):
        messages = _history(list(_records(session.path)))
        if not messages:
            msg = "The Claude Code session has no supported conversation history."
            raise ClaudeSessionError(msg)
        await save_thread_seed(
            thread_id,
            {
                "messages": messages,
                "_session_cost_usd": 0.0,
                "_session_cost_breakdown": _empty_cost_breakdown(
                    imported_from="Claude Code"
                ),
            },
            agent_name=agent_name,
            cwd=cwd,
        )
    return thread_id
