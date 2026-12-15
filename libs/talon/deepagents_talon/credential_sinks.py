"""Recognize credential values in Talon text updates and replies."""

import re

CREDENTIAL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"lsv2_(?:pt|sk)_[A-Za-z0-9]{20,}"
    r"|(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}(?![A-Za-z0-9])"
    r"|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|github_pat_[A-Za-z0-9_]{40,}"
    r"|xox[abprs]-[A-Za-z0-9-]{20,}"
    r"|sk-[A-Za-z0-9_-]{32,}"
    r")"
    r"|(?P<label>(?i:\baws_secret_access_key)\b[\"']?[ \t]*[:=][ \t]*[\"']?)"
    r"(?P<aws_value>[A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])"
)


def redact_credentials(text: str) -> str:
    """Replace recognizable credentials while preserving the surrounding text.

    Args:
        text: Outgoing reply or tool error.

    Returns:
        Text with each matched value replaced by `[redacted]`.
    """
    return CREDENTIAL_PATTERN.sub(r"\g<label>[redacted]", text)
