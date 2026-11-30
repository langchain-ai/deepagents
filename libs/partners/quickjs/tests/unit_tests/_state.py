"""Read the snapshot channel, which public state reads leave out."""

from __future__ import annotations

from typing import Any

from langgraph.pregel._checkpoint import channels_from_checkpoint


def snapshot_payload(agent: Any, config: dict[str, Any]) -> Any:
    """Return the materialized `_quickjs_snapshot_payload`, or `None`."""
    saved = agent.checkpointer.get_tuple(config)
    channels, _ = channels_from_checkpoint(
        agent.channels, saved.checkpoint, saver=agent.checkpointer, config=saved.config
    )
    channel = channels["_quickjs_snapshot_payload"]
    return channel.get() if channel.is_available() else None
