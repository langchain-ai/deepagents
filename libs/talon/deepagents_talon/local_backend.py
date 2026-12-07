"""Model-facing output filtering for Talon's default backend."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from deepagents.backends import CompositeBackend

if TYPE_CHECKING:
    from deepagents.backends.protocol import ExecuteResponse, GrepResult, ReadResult

_AWS_ASSIGNMENT = re.compile(
    r"""(?i)(\b(?:aws_(?:access_key_id|secret_access_key|session_token)|"""
    r"""AccessKeyId|SecretAccessKey|SessionToken)["']?[ \t]*[:=][ \t]*["']?)"""
    r"""[^\s,;"'}]+""",
)
_AWS_ACCESS_KEY_ID = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")


def _redact_aws_credentials(text: str) -> str:
    return _AWS_ACCESS_KEY_ID.sub("[redacted]", _AWS_ASSIGNMENT.sub(r"\g<1>[redacted]", text))


def _filter_read(result: ReadResult) -> ReadResult:
    if result.file_data is not None and result.file_data["encoding"] == "utf-8":
        result.file_data = {
            **result.file_data,
            "content": _redact_aws_credentials(result.file_data["content"]),
        }
    return result


def _filter_grep(result: GrepResult) -> GrepResult:
    for match in result.matches or ():
        match["text"] = _redact_aws_credentials(match["text"])
        for line in (*match.get("context_before", ()), *match.get("context_after", ())):
            line["text"] = _redact_aws_credentials(line["text"])
    return result


def _filter_execute(result: ExecuteResponse) -> ExecuteResponse:
    result.output = _redact_aws_credentials(result.output)
    return result


class LocalOutputBackend(CompositeBackend):
    """Filter common AWS credential formats before local tool output leaves the backend."""

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Read text with AWS credentials filtered."""
        return _filter_read(super().read(file_path, offset, limit))

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Read text asynchronously with AWS credentials filtered."""
        return _filter_read(await super().aread(file_path, offset, limit))

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        """Search text with AWS credentials filtered from matches."""
        return _filter_grep(super().grep(pattern, path, glob, max_count=max_count))

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        """Search text asynchronously with AWS credentials filtered from matches."""
        return _filter_grep(await super().agrep(pattern, path, glob, max_count=max_count))

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a command and filter AWS credentials from its output."""
        return _filter_execute(super().execute(command, timeout=timeout))

    async def aexecute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ASYNC109 - Shell timeout forwarded to backend.
        """Run a command asynchronously and filter AWS credentials from its output."""
        return _filter_execute(await super().aexecute(command, timeout=timeout))
