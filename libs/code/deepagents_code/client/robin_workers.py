"""Translate Robin's worker launch tool name and completion metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

WORKER_LAUNCH_TOOL = "start_async_task"
"""Robin's asynchronous worker launch tool, not dcode's local `task` tool."""

_EVENT_SENDER = "system:event-subscription"
_COMPLETION_LABELS = {
    "success": "Worker result received",
    "error": "Worker result received: failed",
    "timeout": "Worker result received: timed out",
    "interrupted": "Worker result received: interrupted",
}


def _thread_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        normalized = str(UUID(value))
    except ValueError:
        return None
    return normalized if normalized == value.lower() else None


@dataclass(frozen=True, slots=True)
class WorkerResult:
    """A completion delivered by Robin rather than written by the user."""

    event_id: str
    heading: str
    sender: str
    content: str

    @classmethod
    def parse(cls, additional_kwargs: object) -> WorkerResult | None:
        """Read only validated completion metadata from a Robin system delivery.

        Returns:
            The decoded completion, or `None` for any other message.
        """
        if not isinstance(additional_kwargs, Mapping) or not _event_provenance(
            additional_kwargs.get("open_swe_provenance")
        ):
            return None
        data = additional_kwargs.get("open_swe_task_event")
        if not isinstance(data, Mapping) or not (
            event_id := _thread_id(data.get("event_id"))
        ):
            return None
        version = data.get("version")
        if (
            type(version) is not int
            or version != 1
            or data.get("kind") != "completion"
            or data.get("sender_role") != "worker"
            or _thread_id(data.get("task_id")) is None
        ):
            return None
        thread_id = _thread_id(data.get("sender_thread_id"))
        status, content = data.get("status"), data.get("content")
        if (
            thread_id is None
            or not isinstance(content, str)
            or not isinstance(status, str)
            or status not in _COMPLETION_LABELS
        ):
            return None
        label = data.get("sender_label")
        sender = " ".join(label.split()) if isinstance(label, str) else ""
        return cls(
            event_id,
            _COMPLETION_LABELS[status],
            sender or f"Worker {thread_id[-8:]}",
            content,
        )


def _event_provenance(value: object) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("sender") == _EVENT_SENDER
        and value.get("kind") == "system"
        and value.get("surface") == "automation"
    )
