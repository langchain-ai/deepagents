"""Guard Talon's managed text sinks against recognizable credential values."""

from __future__ import annotations

import asyncio
from collections import Counter
from threading import Lock
from typing import TYPE_CHECKING, override

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import EditResult, WriteResult
from deepagents.backends.utils import perform_string_replacement

from deepagents_talon.credential_sinks import CREDENTIAL_PATTERN, redact_credentials
from deepagents_talon.memory import PRIVATE_MEMORY

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents.backends.protocol import BackendProtocol

_PRIVATE_ERROR = "Memory updates are paused in privacy mode."
_CREDENTIAL_ERROR = "Memory update blocked: remove the credential value and retry."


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
        """Protect memory and Planner updates on the host filesystem.

        Args:
            assistant_dir: Assistant home containing memory and Planner files.
            default: Backend for paths outside mounted routes.
            routes: Path prefixes mapped to their backends.
            artifacts_root: Root for offloaded tool results.
            local_root: Working directory for local paths, omitted for a sandbox.
        """
        super().__init__(default=default, routes=routes, artifacts_root=artifacts_root)
        self._memory_root = (assistant_dir / "memory").resolve()
        self._planner_root = (assistant_dir / "planner").resolve()
        self._local_root = local_root
        self._mutation_lock = Lock()

    def _host_path(self, path: str) -> Path | None:
        for prefix, backend in self.sorted_routes:
            if path.startswith(prefix) or path == prefix.rstrip("/"):
                if not isinstance(backend, FilesystemBackend):
                    return None
                return backend.cwd / path[len(prefix) :].lstrip("/")
        return self._local_root / path if self._local_root is not None else None

    def _read_only_memory(self, path: str) -> bool:
        sources = PRIVATE_MEMORY.get()
        if sources is None or (destination := self._host_path(path)) is None:
            return False
        try:
            resolved = destination.resolve()
            return resolved.is_relative_to(self._memory_root) or any(
                resolved == source.resolve()
                for raw in sources
                if (source := self._host_path(raw)) is not None
            )
        except OSError, RuntimeError:
            return True

    def _managed_path(self, path: str) -> str | None:
        destination = self._host_path(path)
        if destination is None:
            return None
        try:
            resolved = destination.resolve()
        except OSError, RuntimeError:
            return path
        for root in (self._memory_root, self._planner_root):
            if resolved.is_relative_to(root):
                return str(resolved.relative_to(root))
        return None

    @override
    def write(self, file_path: str, content: str) -> WriteResult:
        if self._read_only_memory(file_path):
            return WriteResult(error=_PRIVATE_ERROR)
        managed_path = self._managed_path(file_path)
        if managed_path is None:
            return super().write(file_path, content)
        if CREDENTIAL_PATTERN.search(content) or CREDENTIAL_PATTERN.search(managed_path):
            return WriteResult(error=_CREDENTIAL_ERROR)
        with self._mutation_lock:
            return super().write(file_path, content)

    @override
    async def awrite(self, file_path: str, content: str) -> WriteResult:
        if self._host_path(file_path) is not None:
            return await asyncio.to_thread(self.write, file_path, content)
        return await super().awrite(file_path, content)

    @override
    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        if self._read_only_memory(file_path):
            return EditResult(error=_PRIVATE_ERROR)
        if self._managed_path(file_path) is None:
            return super().edit(file_path, old_string, new_string, replace_all=replace_all)
        with self._mutation_lock:
            return self._edit_protected(file_path, old_string, new_string, replace_all=replace_all)

    @override
    async def aedit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        if self._host_path(file_path) is not None:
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
        if _credential_values(updated) - _credential_values(content):
            return EditResult(error=_CREDENTIAL_ERROR)
        written = super().write(path, updated)
        if written.error is not None:
            return EditResult(error=redact_credentials(written.error))
        return EditResult(path=written.path, occurrences=occurrences)


def _credential_values(text: str) -> Counter[str]:
    return Counter(match["aws_value"] or match[0] for match in CREDENTIAL_PATTERN.finditer(text))


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")
