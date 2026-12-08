"""Tests for stamping the LangSmith trace owner onto stream config metadata."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langsmith import Client

from deepagents_code._langsmith_owner import (
    OWNER_METADATA_KEY,
    resolve_owner_ls_user_id,
)
from deepagents_code.config import build_stream_config

_OWNER = "0f8a1d52-3b6e-4c1a-9d8e-2f7b6c5a4e31"


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answer `/me/ls_user_id` for the personal key only, recording each key."""
    seen: list[str] = []

    def _request(self: Client, method: str, path: str, **_: object) -> MagicMock:
        seen.append(self.api_key or "")
        assert (method, path) == ("GET", "/me/ls_user_id")
        if self.api_key != "personal":
            msg = "403 Forbidden"
            raise RuntimeError(msg)
        return MagicMock(json=MagicMock(return_value=_OWNER))

    monkeypatch.setattr(Client, "request_with_retries", _request)
    return seen


@pytest.fixture
def shared_key_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trace through a shared key while the launch shell has a personal key.

    Bootstrap snapshots the personal key, then replaces the canonical variable
    with the shared one.
    """
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("DEEPAGENTS_CODE_LANGSMITH_API_KEY", "shared")
    monkeypatch.setenv("LANGSMITH_API_KEY", "personal")


@pytest.mark.usefixtures("shared_key_tracing")
def test_personal_key_identifies_owner_behind_shared_key(
    lookups: list[str],
) -> None:
    config = build_stream_config("thread-1", None)

    assert config["metadata"][OWNER_METADATA_KEY] == _OWNER
    assert lookups == ["shared", "personal"]


@pytest.mark.usefixtures("shared_key_tracing")
def test_unidentified_owner_is_omitted_and_not_retried(
    monkeypatch: pytest.MonkeyPatch, lookups: list[str]
) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY")

    first = build_stream_config("thread-1", None)
    second = build_stream_config("thread-1", None)

    assert OWNER_METADATA_KEY not in first["metadata"]
    assert OWNER_METADATA_KEY not in second["metadata"]
    assert lookups == ["shared"]


def test_no_lookup_when_tracing_is_off(
    monkeypatch: pytest.MonkeyPatch, lookups: list[str]
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "personal")

    assert resolve_owner_ls_user_id() is None
    assert lookups == []
