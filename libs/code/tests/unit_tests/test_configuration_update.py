"""Tests for Deep Agents Code's handling of GPT-6 `configuration_update` blocks.

The SDK's `ConfigurationUpdateMiddleware` carries `/effort` changes in these
blocks; these tests cover what dcode adds around it.
"""

from typing import Any

import pytest

from deepagents_code.app import _user_message_text
from deepagents_code.cold_cache import (
    cache_identity_params_changed,
    configuration_update_supported,
)


def _block(effort: str) -> dict[str, Any]:
    return {"type": "configuration_update", "reasoning": {"effort": effort}}


@pytest.mark.parametrize(
    ("spec", "last_spec", "changed"),
    [
        ("openai:gpt-6", "openai:gpt-6", False),
        ("openai:gpt-6.1-mini", "openai:gpt-6.1-mini", False),
        ("openai:gpt-6", "openai:gpt-6-mini", True),
        ("openai:gpt-5.6", "openai:gpt-5.6", True),
        ("anthropic:claude-opus-5", "anthropic:claude-opus-5", True),
    ],
)
def test_effort_change_moves_cache_identity_only_without_configuration_update(
    spec: str,
    last_spec: str,
    changed: bool,
) -> None:
    assert (
        cache_identity_params_changed(
            {"reasoning_effort": "high"},
            {"reasoning_effort": "medium"},
            model_spec=spec,
            last_spec=last_spec,
        )
        is changed
    )


def test_configuration_update_respects_chat_completions_opt_out() -> None:
    assert configuration_update_supported("openai:gpt-6")
    assert not configuration_update_supported(
        "openai:gpt-6", {"use_responses_api": False}
    )
    assert not configuration_update_supported("openai:anthropic/claude-opus-5")


def test_cache_params_other_than_effort_still_move_identity() -> None:
    assert cache_identity_params_changed(
        {"reasoning_effort": "high", "prompt_cache_retention": "24h"},
        {"reasoning_effort": "medium"},
        model_spec="openai:gpt-6",
        last_spec="openai:gpt-6",
    )


def test_resumed_user_message_hides_configuration_update() -> None:
    assert _user_message_text([_block("high"), {"type": "text", "text": "hi"}]) == "hi"


@pytest.mark.parametrize(("default", "changed"), [("medium", False), (None, True)])
def test_clearing_effort_warns_without_a_known_default(
    monkeypatch: pytest.MonkeyPatch, default: str | None, changed: bool
) -> None:
    """`/effort clear` can only ride a block when the default level is known."""
    monkeypatch.setattr(
        "deepagents_code.reasoning_effort.default_effort_for_model",
        lambda _spec: default,
    )
    assert (
        cache_identity_params_changed(
            {},
            {"reasoning_effort": "high"},
            model_spec="openai:gpt-6",
            last_spec="openai:gpt-6",
        )
        is changed
    )
