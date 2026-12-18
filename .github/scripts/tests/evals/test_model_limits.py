from __future__ import annotations

import model_limits as ml


def test_reads_both_limits_from_the_profile() -> None:
    profile = {"max_input_tokens": 1_050_000, "max_output_tokens": 128_000}
    assert ml.limits("openai:gpt-6.1-sol", profile) == (1_050_000, 128_000)


def test_override_fills_a_model_with_no_profile() -> None:
    assert ml.limits("fireworks:accounts/fireworks/models/kimi-k3p1-pro", {}) == (
        1_048_576,
        262_144,
    )


def test_missing_or_non_integer_limits_are_none() -> None:
    assert ml.limits("openai:unknown", {}) == (None, None)
    assert ml.limits("openai:unknown", {"max_input_tokens": "big"}) == (None, None)


def test_cli_prints_null_for_missing_limits(monkeypatch, capsys) -> None:
    monkeypatch.setattr(ml, "load_profile", lambda _spec: {"max_input_tokens": 200_000})
    assert ml.main(["anthropic:some-model"]) == 0
    assert capsys.readouterr().out == "200000 null\n"


def test_cli_rejects_wrong_arguments(capsys) -> None:
    assert ml.main([]) == 2
    assert "usage" in capsys.readouterr().err


def test_full_window_output_is_capped_at_a_quarter() -> None:
    profile = {"max_input_tokens": 1_048_576, "max_output_tokens": 1_048_576}
    assert ml.limits("fireworks:accounts/fireworks/models/kimi-k3", profile) == (
        1_048_576,
        262_144,
    )


def test_output_below_the_cap_threshold_is_kept() -> None:
    profile = {"max_input_tokens": 1_048_573, "max_output_tokens": 262_144}
    assert ml.limits("fireworks:accounts/fireworks/models/glm-5p3", profile) == (
        1_048_573,
        262_144,
    )
