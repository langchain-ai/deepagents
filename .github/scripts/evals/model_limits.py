"""Context window and output limit for one eval model, from its LangChain profile.

Every Harbor harness (Codex, Claude Code, Pi, Copilot) reads these two numbers
from here, so a model's limits are set once and each harness only maps them to
its own flag. CLIs assume small defaults for models they don't recognize
(128K-258K) and compact early without them.

Usage (run inside the `libs/evals` environment, where the LangChain provider
packages are installed):

    uv run python .github/scripts/evals/model_limits.py anthropic:claude-opus-5-5

Prints `<max_input_tokens> <max_output_tokens>`, with `null` for a limit the
profile doesn't give.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping

PROFILE_OVERRIDES: dict[str, dict[str, int]] = {
    "fireworks:accounts/fireworks/models/kimi-k3p1-pro": {
        "max_input_tokens": 1_048_576,
        "max_output_tokens": 262_144,
    },
}
"""Limits for eval models LangChain ships no profile for, keyed by model spec."""


def limits(spec: str, profile: Mapping[str, object]) -> tuple[int | None, int | None]:
    """Return `(max_input_tokens, max_output_tokens)` for `spec`.

    Overrides win over the profile, field by field. An output limit that fills
    95% of the window or more, as some catalogs list, is capped at a quarter of
    the window, matching the SDK's summarization budget: harnesses set the
    output aside from the window, and a full-window output leaves no input.
    """
    merged = {**profile, **PROFILE_OVERRIDES.get(spec, {})}
    window = merged.get("max_input_tokens")
    output = merged.get("max_output_tokens")
    window = window if isinstance(window, int) else None
    output = output if isinstance(output, int) else None
    if window is not None and output is not None and output >= int(window * 0.95):
        output = window // 4
    return window, output


def load_profile(spec: str) -> Mapping[str, object]:
    """Return the LangChain profile for `spec`, or `{}` if there is none.

    The placeholder key only satisfies client construction; nothing is sent.
    """
    from langchain.chat_models import init_chat_model  # only installed in libs/evals

    try:
        model = init_chat_model(spec, api_key="unused")
    except Exception:  # noqa: BLE001  # an unknown provider just means no profile
        return {}
    return model.profile or {}


def main(argv: list[str] | None = None) -> int:
    """CLI: print the limits for the model spec given as the only argument."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: model_limits.py <provider:model>", file=sys.stderr)
        return 2
    spec = args[0]
    window, output = limits(spec, load_profile(spec))
    print(
        " ".join("null" if value is None else str(value) for value in (window, output))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
