"""Boolean parsing for Talon's existing environment flag vocabularies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

BASIC_FLAGS = {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}
SWITCH_FLAGS = {**BASIC_FLAGS, "on": True, "off": False}
PAIRING_FLAGS = {**SWITCH_FLAGS, "enabled": True, "disabled": False}


def parse_flag(
    value: str | None,
    *,
    tokens: Mapping[str, bool] = SWITCH_FLAGS,
    strip: bool = True,
    blank: bool | None = None,
) -> bool | None:
    """Return the parsed flag, or `None` for a token the caller does not accept."""
    if value is None:
        return blank
    normalized = (value.strip() if strip else value).lower()
    return tokens.get(normalized) if normalized else blank


def basic_flag_enabled(value: str) -> bool:
    """Return whether a basic opt-in flag is truthy, without stripping whitespace."""
    return parse_flag(value, tokens=BASIC_FLAGS, strip=False) is True
