"""Guard Talon's managed text sinks against recognizable credential values."""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from threading import Lock
from typing import TYPE_CHECKING, override

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import EditResult, WriteResult
from deepagents.backends.utils import perform_string_replacement

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents.backends.protocol import BackendProtocol

_CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"lsv2_(?:pt|sk)_[A-Za-z0-9]{20,}"
    r"|(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}(?![A-Za-z0-9])"
    r"|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|github_pat_[A-Za-z0-9_]{40,}"
    r"|xox[abprs]-[A-Za-z0-9-]{20,}"
    r"|sk-[A-Za-z0-9_-]{32,}"
    r")"
    r"|(?P<label>(?i:\baws_secret_access_key)\b[\"']?[ \t]*[:=][ \t]*[\"']?)"
    r"[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])"
)
_CREDENTIAL_ERROR = "Memory update blocked: remove the credential value and retry."


def redact_credentials(text: str) -> str:
    """Replace recognized credential values, retaining surrounding text."""
    return _CREDENTIAL.sub(r"\g<label>[redacted]", text)


class ProtectedMemoryBackend(CompositeBackend):
    """Guard text writes and edits to Talon's managed memory and planner directories."""

    def __init__(
        self,
        *,
        assistant_dir: Path,
        default: BackendProtocol,
        routes: dict[str, BackendProtocol],
        artifacts_root: str = "/",
        local_root: Path | None = None,
    ) -> None:
        """Keep the existing routes and protect their managed local destinations."""
        super().__init__(default=default, routes=routes, artifacts_root=artifacts_root)
        self._roots = tuple((assistant_dir / name).resolve() for name in ("memory", "planner"))
        self._local_root = local_root
        self._mutation_lock = Lock()

    def _protects(self, path: str) -> bool:
        for prefix, backend in self.sorted_routes:
            if path.startswith(prefix) or path == prefix.rstrip("/"):
                if not isinstance(backend, FilesystemBackend):
                    return False
                destination = backend.cwd / path[len(prefix) :].lstrip("/")
                break
        else:
            if self._local_root is None:
                return False
            destination = self._local_root / path
        try:
            resolved = destination.resolve()
        except OSError, RuntimeError:
            return True
        return any(resolved.is_relative_to(root) for root in self._roots)

    @override
    def write(self, file_path: str, content: str) -> WriteResult:
        if not self._protects(file_path):
            return super().write(file_path, content)
        if _CREDENTIAL.search(content) or _CREDENTIAL.search(file_path):
            return WriteResult(error=_CREDENTIAL_ERROR)
        with self._mutation_lock:
            return super().write(file_path, content)

    @override
    async def awrite(self, file_path: str, content: str) -> WriteResult:
        if self._protects(file_path):
            return await asyncio.to_thread(self.write, file_path, content)
        return await super().awrite(file_path, content)

    @override
    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        if not self._protects(file_path):
            return super().edit(file_path, old_string, new_string, replace_all=replace_all)
        if _CREDENTIAL.search(file_path):
            return EditResult(error=_CREDENTIAL_ERROR)
        with self._mutation_lock:
            return self._edit_protected(file_path, old_string, new_string, replace_all=replace_all)

    @override
    async def aedit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        if self._protects(file_path):
            return await asyncio.to_thread(
                self.edit, file_path, old_string, new_string, replace_all=replace_all
            )
        return await super().aedit(file_path, old_string, new_string, replace_all=replace_all)

    def _edit_protected(self, path: str, old: str, new: str, *, replace_all: bool) -> EditResult:
        downloaded = self.download_files([path])[0]
        if downloaded.content is None:
            return EditResult(error=f"Cannot edit file: {downloaded.error}")
        try:
            content = _normalize_newlines(downloaded.content.decode("utf-8"))
        except UnicodeDecodeError:
            return EditResult(error="Cannot edit a file that is not UTF-8.")
        result = perform_string_replacement(
            content, _normalize_newlines(old), _normalize_newlines(new), replace_all=replace_all
        )
        if isinstance(result, str):
            return EditResult(error=redact_credentials(result))
        updated, occurrences = result
        if _credential_matches(updated) - _credential_matches(content):
            return EditResult(error=_CREDENTIAL_ERROR)
        written = super().write(path, updated)
        if written.error is not None:
            return EditResult(error=redact_credentials(written.error))
        return EditResult(path=written.path, occurrences=occurrences)


def _credential_matches(text: str) -> Counter[str]:
    return Counter(match[0] for match in _CREDENTIAL.finditer(text))


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")
