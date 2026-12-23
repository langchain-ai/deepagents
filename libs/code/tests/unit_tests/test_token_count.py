"""Tests for loading the OpenAI tokenizer without blocking callers."""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from deepagents_code import token_count


@pytest.fixture
def fresh_loader(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Reset the process-wide encoder and hold `get_encoding` until released.

    Returns:
        The event that lets the fake `get_encoding` return.
    """
    release = threading.Event()

    def get_encoding(name: str) -> SimpleNamespace:
        release.wait(5)
        if name != "o200k_base":
            raise ValueError(name)
        return SimpleNamespace(encode=lambda text, **_: text.split())

    monkeypatch.setitem(
        sys.modules, "tiktoken", SimpleNamespace(get_encoding=get_encoding)
    )
    monkeypatch.setattr(token_count, "_started", False)
    monkeypatch.setattr(token_count, "_loaded", threading.Event())
    monkeypatch.setattr(token_count, "_encoder", None)
    return release


def test_background_load_returns_none_until_ready(
    fresh_loader: threading.Event,
) -> None:
    assert token_count.openai_encoder(wait=False) is None
    fresh_loader.set()
    counter = token_count.token_counter("openai")
    assert counter is not None
    assert counter("three short words") == 3


def test_failed_load_falls_back_to_estimates(
    monkeypatch: pytest.MonkeyPatch, fresh_loader: threading.Event
) -> None:
    monkeypatch.setattr(token_count, "OPENAI_ENCODING", "missing")
    fresh_loader.set()
    assert token_count.token_counter("openai") is None
    assert token_count.openai_encoder(wait=False) is None


def test_other_providers_estimate() -> None:
    assert token_count.token_counter("anthropic") is None
    assert token_count.token_counter(None) is None


def test_blocking_caller_stops_waiting_for_a_stalled_download(
    monkeypatch: pytest.MonkeyPatch, fresh_loader: threading.Event
) -> None:
    monkeypatch.setattr(token_count, "_LOAD_TIMEOUT", 0.05)
    assert token_count.token_counter("openai") is None
    fresh_loader.set()
    token_count._loaded.wait(5)
    assert token_count.token_counter("openai") is not None
