"""Parse the `extra_options` input of the "📊 Evals - Harbor" workflow.

Rarely used settings share one free-text input instead of taking a dispatch
input each, since `workflow_dispatch` allows at most 25. The input holds
space-separated `key=value` pairs, e.g.
`override_storage_mb=65536 disable_verification=true langsmith_dataset=my-ds`.
Each known key is written to GITHUB_OUTPUT with its default filled in, so the
workflow can pass every one through unconditionally.

Inputs arrive via env (never shell-interpolated):
  EXTRA_OPTIONS  the dispatch's `extra_options` text (may be empty)
"""

from __future__ import annotations

import os
import sys

# Known keys and their defaults when not given.
DEFAULTS = {
    "override_storage_mb": "0",
    "disable_verification": "false",
    "langsmith_dataset": "",
}


def _check(key: str, value: str) -> str:
    """Validate and normalize one option's value."""
    if key == "override_storage_mb":
        if not value.isdigit():
            msg = f"override_storage_mb must be a whole number of MB, got {value!r}"
            raise ValueError(msg)
        return str(int(value))
    if key == "disable_verification":
        if value.lower() not in {"true", "false"}:
            msg = f"disable_verification must be true or false, got {value!r}"
            raise ValueError(msg)
        return value.lower()
    if not value:
        msg = f"{key} needs a value, as {key}=<value>"
        raise ValueError(msg)
    return value


def parse_options(text: str) -> dict[str, str]:
    """Return every known option, given values over defaults.

    Raises:
        ValueError: On an unknown key, a token without `=`, a repeated key,
            or an invalid value.
    """
    options = dict(DEFAULTS)
    given: set[str] = set()
    for token in text.split():
        key, sep, value = token.partition("=")
        if not sep:
            msg = f"expected key=value, got {token!r}"
            raise ValueError(msg)
        if key not in DEFAULTS:
            msg = f"unknown option {key!r}; known options: {', '.join(DEFAULTS)}"
            raise ValueError(msg)
        if key in given:
            msg = f"{key} is given more than once"
            raise ValueError(msg)
        given.add(key)
        options[key] = _check(key, value)
    return options


def main() -> None:
    """Write the parsed options to GITHUB_OUTPUT (stdout when unset)."""
    try:
        options = parse_options(os.environ.get("EXTRA_OPTIONS", ""))
    except ValueError as exc:
        print(f"::error title=Invalid extra_options::{exc}")
        sys.exit(1)
    lines = "".join(f"{key}={value}\n" for key, value in options.items())
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as fh:
            fh.write(lines)
    else:
        sys.stdout.write(lines)


if __name__ == "__main__":
    main()
