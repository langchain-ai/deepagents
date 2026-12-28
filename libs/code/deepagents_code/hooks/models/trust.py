"""On-disk schema for persisted workspace trust."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

STORE_VERSION: Literal[1] = 1


class HooksTrustEntry(BaseModel):
    """Persisted trust record for one canonical workspace root."""

    model_config = ConfigDict(extra="ignore")

    trusted_at: str
    """UTC ISO-8601 timestamp when the workspace was trusted."""


class HooksTrustStore(BaseModel):
    """Versioned on-disk trust store for project-scoped hooks."""

    model_config = ConfigDict(extra="ignore")

    version: Literal[1] = STORE_VERSION
    """Schema version; unsupported versions are ignored on read."""

    projects: dict[str, HooksTrustEntry] = {}
    """Map of canonical workspace roots to trust entries."""
