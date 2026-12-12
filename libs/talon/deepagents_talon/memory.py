"""Memory loading for long-lived Talon conversations."""

from __future__ import annotations

import asyncio
import re
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, override

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import EditResult, WriteResult
from deepagents.backends.utils import perform_string_replacement
from deepagents.middleware.memory import MemoryMiddleware
from langchain_core.messages import SystemMessage

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents.backends.protocol import BackendProtocol
    from deepagents.middleware.memory import MemoryState, MemoryStateUpdate
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime

PROMPT_CACHE_TTL: Literal["5m", "1h"] = "1h"
"""Lifetime of every Anthropic cache breakpoint Talon sets.

Anthropic rejects a request whose longer-lived breakpoint follows a shorter-lived
one, so the memory breakpoint must use the same lifetime as prompt caching.
"""


class TalonMemoryMiddleware(MemoryMiddleware):
    """Reload configured memory sources before every turn."""

    @property
    def name(self) -> str:
        """Replace the SDK memory middleware in its existing stack position."""
        return "MemoryMiddleware"

    def before_agent(
        self, state: MemoryState, runtime: Runtime, config: RunnableConfig
    ) -> MemoryStateUpdate | None:
        """Read current sources without changing the incoming checkpoint state."""
        state = state.copy()
        state.pop("memory_contents", None)
        return super().before_agent(state, runtime, config)

    async def abefore_agent(
        self, state: MemoryState, runtime: Runtime, config: RunnableConfig
    ) -> MemoryStateUpdate | None:
        """Read current sources without changing the incoming checkpoint state."""
        state = state.copy()
        state.pop("memory_contents", None)
        return await super().abefore_agent(state, runtime, config)

    def modify_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """Give the SDK's system-prompt cache breakpoint Talon's cache lifetime.

        Args:
            request: Model request to modify.

        Returns:
            Request with memory injected and its breakpoint set to `PROMPT_CACHE_TTL`.
        """
        request = super().modify_request(request)
        system = request.system_message
        if system is None or not system.content_blocks:
            return request
        blocks = list(system.content_blocks)
        last = blocks[-1]
        if not isinstance(last, dict) or last.get("cache_control") != {"type": "ephemeral"}:
            return request
        control = {"type": "ephemeral", "ttl": PROMPT_CACHE_TTL}
        blocks[-1] = {**last, "cache_control": control}  # ty: ignore[invalid-assignment]
        return request.override(system_message=SystemMessage(content_blocks=blocks))


_CREDENTIAL = re.compile(
    r"(?P<langsmith>lsv2_(?:pt|sk)_)[A-Za-z0-9]{20,}"
    r"|(?P<aws_id>AKIA)[0-9A-Z]{16}"
    r"|(?P<github>gh[pousr]_)[A-Za-z0-9]{30,}"
    r"|(?P<github_pat>github_pat_)[A-Za-z0-9_]{40,}"
    r"|(?P<slack>xox[abposr]-)[A-Za-z0-9-]{20,}"
    r"|(?P<openai>sk-)[A-Za-z0-9_-]{32,}"
    r"""|(?P<assignment>(?i:\baws_secret_access_key)\b["']?[ \t]*[:=][ \t]*["']?)"""
    r"[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])"
)
_CREDENTIAL_ERROR = "Credential detected. Record a short suffix or fingerprint instead."


def redact_credentials(text: str) -> str:
    """Mask credentials while retaining their prefix and last four characters."""
    return _CREDENTIAL.sub(_mask_credential, text)


def _mask_credential(match: re.Match[str]) -> str:
    return f"{match.group(match.lastindex or 0)}[redacted]{match[0][-4:]}"


class ProtectedMemoryBackend(CompositeBackend):
    """Reject credentials in writes to the assistant's memory and planner files."""

    def __init__(
        self,
        *,
        assistant_dir: Path,
        default: BackendProtocol,
        routes: dict[str, BackendProtocol],
        artifacts_root: str = "/",
        local_root: Path | None = None,
    ) -> None:
        """Configure the protected roots and the existing backend routes."""
        super().__init__(default=default, routes=routes, artifacts_root=artifacts_root)
        self._protected = tuple((assistant_dir / name).resolve() for name in ("memory", "planner"))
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
            return False
        return any(resolved.is_relative_to(root) for root in self._protected)

    @override
    def write(self, file_path: str, content: str) -> WriteResult:
        if not self._protects(file_path):
            return super().write(file_path, content)
        if _CREDENTIAL.search(content):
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
        if _CREDENTIAL.search(updated):
            return EditResult(error=_CREDENTIAL_ERROR)
        written = super().write(path, updated)
        if written.error is not None:
            return EditResult(error=redact_credentials(written.error))
        return EditResult(path=written.path, occurrences=occurrences)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")
