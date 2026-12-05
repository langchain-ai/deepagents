from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest


def talon_events(
    caplog: pytest.LogCaptureFixture, event: str | None = None
) -> list[dict[str, object]]:
    return [
        payload
        for message in caplog.messages
        if message.startswith("talon_event ")
        for payload in [json.loads(message.removeprefix("talon_event "))]
        if event is None or payload.get("event") == event
    ]
