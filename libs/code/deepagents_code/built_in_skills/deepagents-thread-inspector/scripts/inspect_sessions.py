#!/usr/bin/env python3
"""Inspect conversations in the local Deep Agents Code session store."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sqlite3
import subprocess  # noqa: S404  # Used only to probe resolved dcode Python launchers.
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.messages import MessageLikeRepresentation
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

_RUNTIME_IMPORTS = (
    ("langgraph.channels.delta", "DeltaChannel"),
    ("langgraph.checkpoint.serde.jsonplus", "JsonPlusSerializer"),
    ("langgraph.graph.message", "add_messages"),
    ("langgraph.types", "Overwrite"),
)


def _has_runtime() -> bool:
    try:
        for module, symbol in _RUNTIME_IMPORTS:
            getattr(importlib.import_module(module), symbol)
    except AttributeError, ImportError:
        return False
    return True


def _ensure_runtime() -> None:
    if _has_runtime():
        return
    if os.environ.get("DEEPAGENTS_THREAD_INSPECTOR_REEXEC") == "1":
        msg = (
            "The selected Python runtime does not contain Deep Agents Code "
            "dependencies."
        )
        raise SystemExit(msg)

    candidates: list[Path] = []
    for command in ("dcode", "deepagents-code"):
        executable = shutil.which(command)
        if not executable:
            continue
        launcher = Path(executable).resolve()
        try:
            first_line = launcher.read_text(encoding="utf-8").splitlines()[0]
        except OSError, UnicodeDecodeError, IndexError:
            first_line = ""
        if first_line.startswith("#!"):
            candidates.append(Path(first_line[2:].strip()))
        candidates.extend((launcher.parent / "python", launcher.parent / "python3"))

    seen: set[str] = set()
    for candidate in candidates:
        candidate_key = str(candidate.absolute())
        if candidate_key in seen or not candidate.is_file():
            continue
        seen.add(candidate_key)
        try:
            check = subprocess.run(  # noqa: S603  # Runs a resolved dcode interpreter.
                [
                    str(candidate),
                    "-c",
                    "; ".join(
                        f"from {module} import {symbol}"
                        for module, symbol in _RUNTIME_IMPORTS
                    ),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
        except subprocess.TimeoutExpired, OSError:
            # A hung or non-executable candidate must not abort the search;
            # skip it and fall through to the next one (or the clear error below).
            continue
        if check.returncode == 0:
            env = os.environ.copy()
            env["DEEPAGENTS_THREAD_INSPECTOR_REEXEC"] = "1"
            os.execve(  # noqa: S606  # Replaces this process with that interpreter.
                str(candidate),
                [str(candidate), str(Path(__file__).resolve()), *sys.argv[1:]],
                env,
            )

    msg = "Could not import Deep Agents Code dependencies or locate dcode on PATH."
    raise SystemExit(msg)


def _default_db_path() -> Path:
    """Return the sessions DB path dcode itself would use.

    Returns:
        The default sessions database path.

    Raises:
        SystemExit: If `DEEPAGENTS_HOME` is set to a value dcode rejects, so
            this script never reads a database dcode never writes.
    """
    explicit = os.environ.get("DEEPAGENTS_SESSIONS_DB")
    if explicit:
        return Path(explicit).expanduser()
    try:
        from deepagents_code._paths import get_deepagents_home  # noqa: PLC2701
    except ImportError:
        # Standalone fallback. It must apply the same rules as
        # `_paths._resolve_profile_root`: relative paths and `~user` forms are
        # rejected rather than coerced, because a lenient reading here would
        # silently inspect a different profile than the app uses.
        configured = os.environ.get("DEEPAGENTS_HOME")
        if not configured:
            home = Path.home() / ".deepagents"
        elif configured.startswith("~/"):
            home = Path.home() / configured[2:].lstrip("/")
        elif configured.startswith("~") or not Path(configured).is_absolute():
            msg = (
                f"Invalid DEEPAGENTS_HOME {configured!r}: use an absolute path "
                "or a path beginning with '~/'."
            )
            raise SystemExit(msg) from None
        else:
            home = Path(configured)
    else:
        home = get_deepagents_home()
    return home / ".state" / "sessions.db"


def _connect_read_only(path: Path) -> sqlite3.Connection:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        msg = f"Sessions database not found: {resolved}"
        raise SystemExit(msg)
    conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    missing = {"checkpoints", "writes"} - tables
    if missing:
        conn.close()
        names = ", ".join(sorted(missing))
        msg = f"Not a supported sessions database; missing tables: {names}"
        raise SystemExit(msg)
    return conn


def _resolve_thread_id(conn: sqlite3.Connection, value: str) -> str:
    exact = conn.execute(
        "SELECT 1 FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = '' LIMIT 1",
        (value,),
    ).fetchone()
    if exact:
        return value
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    rows = conn.execute(
        "SELECT DISTINCT thread_id FROM checkpoints "
        "WHERE checkpoint_ns = '' AND thread_id LIKE ? ESCAPE '\\' "
        "ORDER BY thread_id LIMIT 11",
        (escaped + "%",),
    ).fetchall()
    matches = [str(row[0]) for row in rows]
    if not matches:
        msg = f"Thread not found: {value}"
        raise SystemExit(msg)
    if len(matches) > 1:
        rendered = "\n".join(f"  {match}" for match in matches[:10])
        msg = f"Thread prefix is ambiguous:\n{rendered}"
        raise SystemExit(msg)
    return matches[0]


def _decode_metadata(
    value: object, warnings: list[str] | None = None
) -> dict[str, object]:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            if warnings is not None:
                warnings.append("Checkpoint metadata was not valid UTF-8.")
            return {}
    if not isinstance(value, str) or not value:
        return {}
    try:
        decoded = json.loads(value)
    except ValueError:
        if warnings is not None:
            warnings.append("Checkpoint metadata was not valid JSON.")
        return {}
    if not isinstance(decoded, dict):
        return {}
    return {str(key): item for key, item in decoded.items()}


def _thread_name(
    conn: sqlite3.Connection, thread_id: str, metadata: dict[str, object]
) -> str | None:
    """Prefer the durable name over potentially stale checkpoint metadata.

    Returns:
        Saved name, latest checkpoint name, or `None` for an unnamed thread.
    """
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("dcode_thread_names",),
    ).fetchone():
        row = conn.execute(
            "SELECT name FROM dcode_thread_names WHERE thread_id = ?", (thread_id,)
        ).fetchone()
        if row:
            return str(row[0])
    name = metadata.get("thread_name")
    return name if isinstance(name, str) else None


def _thread_summary(
    conn: sqlite3.Connection,
    thread_id: str,
    message_count: int | None = None,
    warnings: list[str] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    aggregate = conn.execute(
        "SELECT COUNT(*) AS checkpoint_count, "
        "MIN(json_extract(metadata, '$.updated_at')) AS created_at, "
        "MAX(json_extract(metadata, '$.updated_at')) AS updated_at, "
        "MAX(checkpoint_id) AS latest_checkpoint_id "
        "FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ''",
        (thread_id,),
    ).fetchone()
    latest = conn.execute(
        "SELECT metadata FROM checkpoints "
        "WHERE thread_id = ? AND checkpoint_ns = '' "
        "ORDER BY checkpoint_id DESC LIMIT 1",
        (thread_id,),
    ).fetchone()
    metadata = _decode_metadata(latest[0] if latest else None, warnings)
    writes_count = conn.execute(
        "SELECT COUNT(*) FROM writes WHERE thread_id = ? AND checkpoint_ns = ''",
        (thread_id,),
    ).fetchone()[0]
    summary: dict[str, object] = {
        "thread_id": thread_id,
        "thread_name": _thread_name(conn, thread_id, metadata),
        "agent_name": metadata.get("agent_name"),
        "created_at": aggregate["created_at"],
        "updated_at": aggregate["updated_at"],
        "latest_checkpoint_id": aggregate["latest_checkpoint_id"],
        "checkpoint_count": aggregate["checkpoint_count"],
        "writes_count": writes_count,
        "git_branch": metadata.get("git_branch"),
        "git_commit_sha": metadata.get("git_commit_sha"),
        "cwd": metadata.get("cwd"),
        "repository_name": metadata.get("repository_name"),
        "repository_url": metadata.get("repository_url"),
    }
    if message_count is not None:
        summary["message_count"] = message_count
    return summary, metadata


def _list_threads(conn: sqlite3.Connection, limit: int) -> list[dict[str, object]]:
    rows = conn.execute(
        "SELECT thread_id, "
        "MAX(json_extract(metadata, '$.updated_at')) AS updated_at, "
        "MIN(json_extract(metadata, '$.updated_at')) AS created_at, "
        "MAX(json_extract(metadata, '$.agent_name')) AS agent_name, "
        "MAX(json_extract(metadata, '$.git_branch')) AS git_branch, "
        "MAX(json_extract(metadata, '$.cwd')) AS cwd, "
        "COUNT(*) AS checkpoint_count "
        "FROM checkpoints WHERE checkpoint_ns = '' "
        "GROUP BY thread_id ORDER BY updated_at DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


_STORED_MESSAGES_SQL = (
    "SELECT checkpoint_id, type, checkpoint FROM checkpoints "
    "WHERE thread_id = ? AND checkpoint_ns = '' "
    "AND COALESCE(json_extract(metadata, "
    "'$.counters_since_delta_snapshot.messages[1]'), 0) = 0 "
    "ORDER BY checkpoint_id DESC LIMIT ?"
)
"""Root checkpoints that can store the `messages` value, newest first.

LangGraph stores the full list in a checkpoint only at times: when the
`messages` channel snapshots, when a thread is seeded, and in every checkpoint
of a thread that does not use a `DeltaChannel`. The metadata of such a
checkpoint has no count of supersteps since the last snapshot. A checkpoint
from before the first superstep has no count either but stores no value, so
each match must be decoded.
"""

_MAX_STORED_CANDIDATES = 4
"""Checkpoints to decode in the search for a stored `messages` value.

Only a checkpoint from before the first superstep of a thread matches the
search without storing a value, so a few matches are enough. The limit bounds
the work for a thread whose checkpoints cannot be decoded.
"""


def _load_inline_messages(
    conn: sqlite3.Connection,
    thread_id: str,
    serde: JsonPlusSerializer,
    warnings: list[str] | None = None,
) -> tuple[str, list[MessageLikeRepresentation]] | None:
    """Return the newest `messages` value that a root checkpoint stores.

    Returns:
        The ID of the checkpoint and its stored messages, or `None` when no
            checkpoint stores a readable value.
    """
    rows = conn.execute(_STORED_MESSAGES_SQL, (thread_id, _MAX_STORED_CANDIDATES))
    # Rows are read one at a time, so an older checkpoint is decoded only when
    # a newer match stores no readable value.
    for row in rows:
        inline = _stored_messages(row, serde, warnings)
        if inline is not None:
            return str(row["checkpoint_id"]), inline
    return None


def _stored_messages(
    row: sqlite3.Row, serde: JsonPlusSerializer, warnings: list[str] | None
) -> list[MessageLikeRepresentation] | None:
    """Return the `messages` list that one checkpoint row stores.

    Returns:
        The stored messages, or `None` when the row stores no readable list.
    """
    from langgraph.channels.delta import DeltaChannel

    stored = _channel_values(row, serde, warnings).get("messages")
    if stored is None:
        return None
    # The channel restores a snapshot or a plain list. The reducer only
    # applies writes, so reading a stored value never calls it.
    channel = DeltaChannel(lambda state, _writes: state)
    inline = channel.from_checkpoint(stored).get()
    if isinstance(inline, list):
        return list(cast("list[MessageLikeRepresentation]", inline))
    # Present but malformed: read older data instead of reporting an empty
    # conversation for a thread that may hold real messages.
    if warnings is not None:
        warnings.append(
            f"Stored messages of checkpoint {row['checkpoint_id']} were "
            "malformed; messages are rebuilt from older data and can be "
            "incomplete."
        )
    return None


def _channel_values(
    row: sqlite3.Row, serde: JsonPlusSerializer, warnings: list[str] | None
) -> dict[str, object]:
    """Decode the channel values that one checkpoint row stores.

    Returns:
        The channel values, or an empty mapping when the row is unreadable.
    """
    if not row["type"] or not row["checkpoint"]:
        return {}
    try:
        checkpoint = serde.loads_typed((row["type"], row["checkpoint"]))
    except Exception as exc:
        # Corrupt checkpoint: read older data rather than aborting, and record
        # why this checkpoint was skipped.
        if warnings is not None:
            warnings.append(
                f"Could not deserialize checkpoint {row['checkpoint_id']} "
                f"({exc}); messages are rebuilt from older data and can be "
                "incomplete."
            )
        return {}
    values = checkpoint.get("channel_values") if isinstance(checkpoint, dict) else None
    return cast("dict[str, object]", values) if isinstance(values, dict) else {}


def _reconstruct_messages(
    conn: sqlite3.Connection,
    thread_id: str,
    warnings: list[str] | None = None,
) -> list[MessageLikeRepresentation]:
    """Rebuild a thread's messages from what LangGraph stored for the thread.

    The conversation is the newest stored `messages` value, followed by the
    `messages` writes saved on that checkpoint and on the checkpoints after
    it. Older writes are not replayed: the stored value already holds what
    they added, they are not always in the table (a run with
    `durability="exit"` that ends on a snapshot stores none), and LangGraph
    can have discarded one that is still there.

    The writes of one checkpoint are applied in task ID order. LangGraph
    applies them in task path order, so the messages that parallel tasks add
    in one superstep can be listed here in a different order.

    Returns:
        The messages of the thread's root conversation, oldest first.
    """
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.graph.message import add_messages
    from langgraph.types import Overwrite

    serde = JsonPlusSerializer()
    checkpoint_id = ""
    messages: list[MessageLikeRepresentation] = []
    stored = _load_inline_messages(conn, thread_id, serde, warnings)
    if stored is not None:
        checkpoint_id, messages = stored
    rows = conn.execute(
        "SELECT checkpoint_id, task_id, idx, type, value FROM writes "
        "WHERE thread_id = ? AND checkpoint_ns = '' AND checkpoint_id >= ? "
        "AND channel = 'messages' "
        "ORDER BY checkpoint_id ASC, task_id ASC, idx ASC",
        (thread_id, checkpoint_id),
    ).fetchall()
    for row in rows:
        type_name = row["type"]
        value = row["value"]
        if not type_name or value is None:
            continue
        try:
            delta = serde.loads_typed((type_name, value))
        except Exception as exc:
            # Skip a single undecodable write and keep replaying the rest.
            if warnings is not None:
                warnings.append(
                    f"Skipped an undecodable write for checkpoint "
                    f"{row['checkpoint_id']} ({exc})."
                )
            continue
        if isinstance(delta, Overwrite):
            if isinstance(delta.value, list):
                # Overwrite replaces the whole channel with its list payload.
                messages = list(cast("list[MessageLikeRepresentation]", delta.value))
            elif warnings is not None:
                # A non-list payload is malformed; preserve accumulated messages
                # rather than silently discarding earlier history.
                warnings.append(
                    f"Ignored a malformed channel overwrite for checkpoint "
                    f"{row['checkpoint_id']}."
                )
        else:
            # `add_messages` normalizes both inputs to a list despite its broad alias.
            messages = cast(
                "list[MessageLikeRepresentation]", add_messages(messages, delta)
            )
    return messages


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            block_type = block.get("type")
            phase = block.get("phase")
            if block_type in {"reasoning", "thinking"} or phase == "analysis":
                continue
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
                continue
            nested = block.get("content")
            if isinstance(nested, str):
                parts.append(nested)
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False, default=str)
    return str(content)


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + "…", True


def _bounded_value(value: object, limit: int) -> tuple[object, bool]:
    try:
        rendered = json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        rendered = str(value)
    if len(rendered) <= limit:
        return value, False
    return rendered[:limit] + "…", True


_ROLE_ALIASES = {"human": "user", "ai": "assistant", "tool": "tool"}


def _message_role(message: object) -> str:
    if isinstance(message, dict):
        raw = message.get("role") or message.get("type") or "unknown"
    else:
        raw = getattr(message, "type", type(message).__name__)
    return _ROLE_ALIASES.get(str(raw), str(raw))


def _message_record(
    index: int,
    message: object,
    max_content: int,
    warnings: list[str] | None = None,
) -> dict[str, object]:
    if isinstance(message, dict):
        content = message.get("content")
        name = message.get("name")
        message_id = message.get("id")
        raw_tool_calls = message.get("tool_calls")
        tool_call_id = message.get("tool_call_id")
        status = message.get("status")
    else:
        content = getattr(message, "content", None)
        name = getattr(message, "name", None)
        message_id = getattr(message, "id", None)
        raw_tool_calls = getattr(message, "tool_calls", None)
        tool_call_id = getattr(message, "tool_call_id", None)
        status = getattr(message, "status", None)
    tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []
    malformed_tool_calls = (
        raw_tool_calls
        if raw_tool_calls and not isinstance(raw_tool_calls, list)
        else None
    )

    text = _content_text(content)
    bounded_text, content_truncated = _truncate(text, max_content)
    record: dict[str, object] = {
        "index": index,
        "role": _message_role(message),
        "name": name,
        "id": message_id,
        "content": bounded_text,
        "content_chars": len(text),
        "content_truncated": content_truncated,
    }
    if tool_calls:
        rendered_calls: list[dict[str, object]] = []
        for call in tool_calls:
            if isinstance(call, dict):
                args, args_truncated = _bounded_value(call.get("args"), max_content)
                rendered_calls.append(
                    {
                        "name": call.get("name"),
                        "id": call.get("id"),
                        "args": args,
                        "args_truncated": args_truncated,
                    }
                )
            else:
                rendered_calls.append({"value": str(call)})
        record["tool_calls"] = rendered_calls
    if malformed_tool_calls is not None:
        # Present but not a list: preserve it as text rather than hiding tool
        # activity, and flag it for the summarizing agent.
        record["tool_calls_malformed"] = str(malformed_tool_calls)
        if warnings is not None:
            warnings.append(
                f"Message {index} had non-list tool_calls; preserved as raw text."
            )
    if tool_call_id:
        record["tool_call_id"] = tool_call_id
    if status:
        record["status"] = status
    return record


def _is_user_message(message: object) -> bool:
    role = _message_role(message)
    if role not in {"user", "human"}:
        return False
    content = (
        message.get("content")
        if isinstance(message, dict)
        else getattr(message, "content", None)
    )
    return not _content_text(content).startswith("[SYSTEM]")


def _turns(
    messages: Sequence[object],
    max_content: int,
    warnings: list[str] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    starts = [
        index for index, message in enumerate(messages) if _is_user_message(message)
    ]
    if not starts:
        return [], [
            _message_record(index, message, max_content, warnings)
            for index, message in enumerate(messages)
        ]
    preamble = [
        _message_record(index, message, max_content, warnings)
        for index, message in enumerate(messages[: starts[0]])
    ]
    turns: list[dict[str, object]] = []
    for turn_index, start in enumerate(starts):
        end = starts[turn_index + 1] if turn_index + 1 < len(starts) else len(messages)
        turns.append(
            {
                "number": turn_index + 1,
                "start_message_index": start,
                "end_message_index": end - 1,
                "messages": [
                    _message_record(index, messages[index], max_content, warnings)
                    for index in range(start, end)
                ],
            }
        )
    return turns, preamble


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect Deep Agents Code thread state without modifying the database."
        )
    )
    parser.add_argument("thread_id", nargs="?", help="Full thread ID or unique prefix")
    parser.add_argument(
        "--db", type=Path, default=_default_db_path(), help="Path to sessions.db"
    )
    parser.add_argument(
        "--mode",
        choices=("summary", "latest-turn", "transcript"),
        default="latest-turn",
    )
    parser.add_argument(
        "--list",
        type=int,
        metavar="N",
        dest="list_limit",
        help="List recent threads (ignores --mode/--max-content/--include-metadata)",
    )
    parser.add_argument(
        "--max-content",
        type=int,
        default=4000,
        help="Maximum characters retained per message or tool-call argument",
    )
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Include latest checkpoint metadata",
    )
    return parser


def main() -> None:
    """Parse arguments, inspect the session store, and write JSON to stdout.

    Raises:
        SystemExit: If the command-line arguments are invalid, the local session
            store is missing or unsupported, or the Deep Agents Code runtime
            cannot be located.
    """
    args = _build_parser().parse_args()
    if args.max_content < 1:
        msg = "--max-content must be positive"
        raise SystemExit(msg)
    if args.list_limit is not None and args.list_limit < 1:
        msg = "--list must be positive"
        raise SystemExit(msg)
    if args.list_limit is None and not args.thread_id:
        msg = "Provide a thread ID or use --list N"
        raise SystemExit(msg)
    if args.list_limit is not None and args.thread_id:
        msg = "Use either a thread ID or --list N, not both"
        raise SystemExit(msg)

    _ensure_runtime()
    collected_warnings: list[str] = []
    result: dict[str, object]
    conn = _connect_read_only(args.db)
    try:
        if args.list_limit is not None:
            if args.include_metadata or args.mode != "latest-turn":
                collected_warnings.append(
                    "--mode and --include-metadata are ignored when listing threads."
                )
            result = {
                "database": str(args.db.expanduser().resolve()),
                "threads": _list_threads(conn, args.list_limit),
            }
        else:
            thread_id = _resolve_thread_id(conn, args.thread_id)
            messages = _reconstruct_messages(conn, thread_id, collected_warnings)
            summary, metadata = _thread_summary(
                conn, thread_id, len(messages), collected_warnings
            )
            result = {
                "database": str(args.db.expanduser().resolve()),
                "thread": summary,
            }
            if args.include_metadata:
                result["latest_metadata"] = metadata
            if args.mode != "summary":
                turns, preamble = _turns(messages, args.max_content, collected_warnings)
                result["turn_count"] = len(turns)
                if args.mode == "latest-turn":
                    latest_turn = turns[-1] if turns else None
                    result["latest_turn"] = latest_turn
                    if latest_turn is not None:
                        latest_turn["stored_turn_number"] = metadata.get("turn_number")
                        latest_turn["turn_id"] = metadata.get("turn_id")
                else:
                    result["preamble"] = preamble
                    result["turns"] = turns
        if collected_warnings:
            result["warnings"] = collected_warnings
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
