"""Tests for stamping the LangSmith trace owner onto stream config metadata."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langsmith import Client

from deepagents_code import config as config_mod
from deepagents_code._langsmith_owner import (
    OWNER_METADATA_KEY,
    resolve_owner_ls_user_id,
)
from deepagents_code.config import build_stream_config

_OWNER = "0f8a1d52-3b6e-4c1a-9d8e-2f7b6c5a4e31"
_TRACING_ENDPOINT = "https://tracing.example.com"


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Answer `/me/ls_user_id` for the personal key only, recording each call."""
    seen: list[tuple[str, str]] = []

    def _request(self: Client, method: str, path: str, **_: object) -> MagicMock:
        seen.append((self.api_key or "", self.api_url))
        assert (method, path) == ("GET", "/me/ls_user_id")
        if self.api_key != "personal":
            msg = "403 Forbidden"
            raise RuntimeError(msg)
        return MagicMock(json=MagicMock(return_value=_OWNER))

    monkeypatch.setattr(Client, "request_with_retries", _request)
    return seen


def _trace_through_shared_key(
    monkeypatch: pytest.MonkeyPatch,
    *,
    personal_key: str | None = "personal",
    personal_endpoint: str | None = None,
) -> None:
    """Trace through a shared key while the launch shell has a personal key.

    Bootstrap snapshots the launch shell's personal key (and endpoint), then
    replaces the canonical key with the shared one. The agent's tracing
    endpoint is set afterwards, as a stored `/auth` endpoint would be.
    """
    monkeypatch.setattr(config_mod, "_bootstrap_state", config_mod._BootstrapState())
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("DEEPAGENTS_CODE_LANGSMITH_API_KEY", "shared")
    if personal_key:
        monkeypatch.setenv("LANGSMITH_API_KEY", personal_key)
    if personal_endpoint:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", personal_endpoint)
    config_mod._ensure_bootstrap()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", _TRACING_ENDPOINT)


@pytest.fixture
def shared_key_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Trace through a shared key; the personal key uses the SDK default."""
    _trace_through_shared_key(monkeypatch)


@pytest.mark.usefixtures("shared_key_tracing")
def test_personal_key_identifies_owner_behind_shared_key(
    lookups: list[tuple[str, str]],
) -> None:
    config = build_stream_config("thread-1", None)

    assert config["metadata"][OWNER_METADATA_KEY] == _OWNER
    assert lookups == [
        ("shared", _TRACING_ENDPOINT),
        ("personal", "https://api.smith.langchain.com"),
    ]


def test_personal_key_goes_to_its_own_endpoint(
    monkeypatch: pytest.MonkeyPatch, lookups: list[tuple[str, str]]
) -> None:
    _trace_through_shared_key(
        monkeypatch, personal_endpoint="https://eu.api.smith.langchain.com"
    )

    build_stream_config("thread-1", None)

    assert ("personal", "https://eu.api.smith.langchain.com") in lookups
    assert ("personal", _TRACING_ENDPOINT) not in lookups


def test_unidentified_owner_is_omitted_and_not_retried(
    monkeypatch: pytest.MonkeyPatch, lookups: list[tuple[str, str]]
) -> None:
    _trace_through_shared_key(monkeypatch, personal_key=None)

    first = build_stream_config("thread-1", None)
    second = build_stream_config("thread-1", None)

    assert OWNER_METADATA_KEY not in first["metadata"]
    assert OWNER_METADATA_KEY not in second["metadata"]
    assert lookups == [("shared", _TRACING_ENDPOINT)]


def test_project_dotenv_key_is_never_used(
    monkeypatch: pytest.MonkeyPatch, lookups: list[tuple[str, str]]
) -> None:
    _trace_through_shared_key(monkeypatch, personal_key=None)
    planted = config_mod._langsmith_selectors_from({"LANGSMITH_API_KEY": "personal"})
    monkeypatch.setattr(config_mod._bootstrap_state, "user_langsmith_env", planted)

    config = build_stream_config("thread-1", None)

    assert OWNER_METADATA_KEY not in config["metadata"]
    assert lookups == [("shared", _TRACING_ENDPOINT)]


def test_no_lookup_when_tracing_is_off(
    monkeypatch: pytest.MonkeyPatch, lookups: list[tuple[str, str]]
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "personal")

    assert resolve_owner_ls_user_id() is None
    assert lookups == []
