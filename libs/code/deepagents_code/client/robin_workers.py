"""Translate Robin's worker tool results and task event envelopes."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from html import unescape
from uuid import UUID

from deepagents_code.client.robin import message_text

WORKER_LAUNCH_TOOL = "start_async_task"
"""Robin's asynchronous worker launch tool, not dcode's local `task` tool."""

_ENVELOPE_OPEN = re.compile(r'<input-message((?: [\w:-]+="[^"]*")+)>')
_ATTRIBUTE = re.compile(r' ([\w:-]+)="([^"]*)"')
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
class WorkerLaunchResult:
    """Outcome decoded from the worker launch tool's JSON result."""

    thread_id: str | None = None
    failed: bool = False

    @classmethod
    def parse(cls, output: str) -> WorkerLaunchResult:
        """Read a launch result, leaving malformed or missing results unknown.

        Returns:
            The worker ID or failure reported by the tool, if available.
        """
        try:
            data: object = json.loads(output)
        except json.JSONDecodeError, RecursionError:
            return cls()
        if not isinstance(data, dict):
            return cls()
        if data.get("success") is False:
            return cls(failed=True)
        return cls(thread_id=_thread_id(data.get("worker_thread_id")))


@dataclass(frozen=True, slots=True)
class WorkerResult:
    """A completion delivered by Robin rather than written by the user."""

    event_id: str
    heading: str
    sender: str
    content: str

    @classmethod
    def parse(cls, content: object, additional_kwargs: object) -> WorkerResult | None:
        """Read only a validated worker completion from Robin's event envelope.

        Returns:
            The decoded completion, or `None` for any other message.
        """
        if not (attributes := _task_event_attributes(content, additional_kwargs)):
            return None
        event_id, encoded = attributes
        try:
            data: object = json.loads(encoded)
        except json.JSONDecodeError, RecursionError:
            return None
        return cls._from_event(event_id, data)

    @classmethod
    def _from_event(cls, event_id: str, data: object) -> WorkerResult | None:
        if not isinstance(data, dict):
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


def _task_event_attributes(
    content: object, additional_kwargs: object
) -> tuple[str, str] | None:
    kwargs = additional_kwargs if isinstance(additional_kwargs, Mapping) else {}
    if "open_swe_provenance" in kwargs and not _event_provenance(
        kwargs.get("open_swe_provenance")
    ):
        return None
    match = _ENVELOPE_OPEN.match(message_text(content).lstrip())
    if not match:
        return None
    pairs = _ATTRIBUTE.findall(match[1])
    attributes = {name: unescape(value) for name, value in pairs}
    if len(attributes) != len(pairs):
        return None
    event_id = _thread_id(attributes.get("event_match"))
    if (
        event_id
        and (encoded := attributes.get("task_event"))
        and _event_provenance(attributes)
    ):
        return event_id, encoded
    return None


def _event_provenance(value: object) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("sender") == _EVENT_SENDER
        and value.get("kind") == "system"
        and value.get("surface") == "automation"
    )
