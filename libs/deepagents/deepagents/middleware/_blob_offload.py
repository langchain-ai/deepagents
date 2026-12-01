"""Content-addressed offload of inline media in human messages and tool results.

Binary blocks are written to a `BlobStore` under the SHA-256 digest of their
bytes and replaced in state with a `deepagents_blob` reference. Model requests
are rehydrated from the store. Initial input checkpoints can still carry inline
payloads.
"""

from __future__ import annotations

import abc
import asyncio
import base64
import binascii
import hashlib
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final

from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage, ToolMessage

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from langgraph.types import Command

    from deepagents.backends.protocol import BackendProtocol

logger = logging.getLogger(__name__)

_BLOB_REF_KEY: Final = "deepagents_blob"
"""Content block key holding the SHA-256 digest of an offloaded payload."""

_MISSING_BLOB_TEXT: Final = (
    "[Binary content from earlier in this conversation is no longer available. Re-read or regenerate it if you still need it.]"
)

_BLOB_PAYLOADS_KEY: Final = "_blob_payloads"
"""Private, untracked state key mapping digests to base64 payloads for the current run."""

_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}")

_DATA_URL_RE: Final = re.compile(r"data:([\w.+-]+/[\w.+-]+);base64,(.*)", re.DOTALL)
"""A base64 `data:` URL, capturing its MIME type and payload."""


class BlobStore(abc.ABC):
    """Where offloaded binary content is kept, addressed by the SHA-256 digest of its bytes.

    A store must keep each blob for as long as a thread references it. Callers verify
    every payload a store returns against its digest, so a store need not.
    Exceptions a store raises are handled by the caller: a failed `put` keeps the
    content inline, and a failed `get` tells the model the content is unavailable.
    """

    @abc.abstractmethod
    def put(self, blobs: Sequence[tuple[str, bytes]]) -> list[str | None]:
        """Store each `(digest, data)` pair.

        Args:
            blobs: Pairs of a payload's SHA-256 hex digest and its bytes.

        Returns:
            One entry per pair, in order: `None` when the blob was stored, or an error.
        """

    @abc.abstractmethod
    def get(self, digests: Sequence[str]) -> list[bytes | None]:
        """Load the bytes of each digest.

        Args:
            digests: SHA-256 hex digests of stored payloads.

        Returns:
            One entry per digest, in order: its bytes, or `None` when the store lacks it.
        """

    async def aput(self, blobs: Sequence[tuple[str, bytes]]) -> list[str | None]:
        """Async version of `put`."""
        return await asyncio.to_thread(self.put, blobs)

    async def aget(self, digests: Sequence[str]) -> list[bytes | None]:
        """Async version of `get`."""
        return await asyncio.to_thread(self.get, digests)


class BackendBlobStore(BlobStore):
    """Keeps blobs as files named by their digest under `prefix` on a backend."""

    def __init__(self, backend: BackendProtocol, prefix: str = "/blobs") -> None:
        """Store blobs on `backend` at `{prefix}/<sha256>`.

        Args:
            backend: Backend the blobs are uploaded to and downloaded from.
            prefix: Directory the blobs are written under.
        """
        self.backend = backend
        self.prefix = prefix.rstrip("/")

    def _path(self, digest: str) -> str:
        return f"{self.prefix}/{digest}"

    def put(self, blobs: Sequence[tuple[str, bytes]]) -> list[str | None]:
        responses = self.backend.upload_files([(self._path(digest), data) for digest, data in blobs])
        return _upload_errors(responses, len(blobs))

    async def aput(self, blobs: Sequence[tuple[str, bytes]]) -> list[str | None]:
        responses = await self.backend.aupload_files([(self._path(digest), data) for digest, data in blobs])
        return _upload_errors(responses, len(blobs))

    def get(self, digests: Sequence[str]) -> list[bytes | None]:
        responses = self.backend.download_files([self._path(digest) for digest in digests])
        return _downloaded(responses, len(digests))

    async def aget(self, digests: Sequence[str]) -> list[bytes | None]:
        responses = await self.backend.adownload_files([self._path(digest) for digest in digests])
        return _downloaded(responses, len(digests))


def _upload_errors(responses: Sequence[Any], count: int) -> list[str | None]:
    errors: list[str | None] = [None if response.error is None else str(response.error) for response in responses[:count]]
    return errors + ["missing_upload_response"] * (count - len(errors))


def _downloaded(responses: Sequence[Any], count: int) -> list[bytes | None]:
    contents: list[bytes | None] = [response.content if response.error is None else None for response in responses[:count]]
    return contents + [None] * (count - len(contents))


_TOOL_BLOB_STORE: ContextVar[BlobStore | None] = ContextVar("_tool_blob_store", default=None)
"""Request-scoped blob storage for tools that explicitly need portable media."""


@contextmanager
def _tool_blob_store(store: BlobStore | None) -> Iterator[None]:
    """Expose blob storage during tool execution without putting it in graph state."""
    token = _TOOL_BLOB_STORE.set(store)
    try:
        yield
    finally:
        _TOOL_BLOB_STORE.reset(token)


def _inline_payload(block: Any) -> tuple[str, str | None] | None:  # noqa: ANN401
    """Return a block's inline base64 payload, and the MIME type when it came from a `data:` URL.

    Covers a standard block's `base64`, a standard block whose `url` is a `data:` URL,
    and an OpenAI-style `image_url` block whose URL is one.
    """
    if not isinstance(block, dict):
        return None
    payload = block.get("base64")
    if isinstance(payload, str):
        return payload, None
    url = block.get("url")
    image_url = block.get("image_url")
    if block.get("type") == "image_url" and isinstance(image_url, dict):
        url = image_url.get("url")
    if isinstance(url, str) and (match := _DATA_URL_RE.fullmatch(url)):
        return match[2], match[1]
    return None


def _stub_block(block: dict[str, Any], digest: str, data_url_mime: str | None) -> dict[str, Any]:
    """Return `block` with its inline payload replaced by a reference to `digest`."""
    if data_url_mime is None:
        return {key: value for key, value in block.items() if key != "base64"} | {_BLOB_REF_KEY: digest}
    if block.get("type") == "image_url":
        return {"type": "image", "mime_type": data_url_mime, _BLOB_REF_KEY: digest}
    stub = {key: value for key, value in block.items() if key != "url"}
    stub.setdefault("mime_type", data_url_mime)
    return stub | {_BLOB_REF_KEY: digest}


def _pending_blobs(messages: Sequence[Any]) -> dict[str, tuple[str, bytes]]:
    """Map each inline base64 payload to its digest and decoded bytes."""
    pending: dict[str, tuple[str, bytes]] = {}
    for message in messages:
        if not isinstance(message, BaseMessage) or not isinstance(message.content, list):
            continue
        for block in message.content:
            inline = _inline_payload(block)
            if inline is None or inline[0] in pending:
                continue
            payload = inline[0]
            try:
                raw = base64.b64decode(payload, validate=True)
            except (ValueError, binascii.Error):
                continue
            pending[payload] = (hashlib.sha256(raw).hexdigest(), raw)
    return pending


def _stub_messages(messages: Sequence[Any], digests: dict[str, str]) -> list[Any]:
    """Replace payloads found in `digests` with blob references."""

    def stub(block: Any) -> Any:  # noqa: ANN401
        inline = _inline_payload(block)
        if inline is None or inline[0] not in digests:
            return block
        payload, data_url_mime = inline
        return _stub_block(block, digests[payload], data_url_mime)

    result = []
    for message in messages:
        if isinstance(message, BaseMessage) and isinstance(message.content, list):
            content = [stub(block) for block in message.content]
            if content != message.content:
                message = message.model_copy(update={"content": content})  # noqa: PLW2901
        result.append(message)
    return result


def _stored_digests(pending: dict[str, tuple[str, bytes]], errors: Sequence[str | None], cache: dict[str, str]) -> dict[str, str]:
    stored: dict[str, str] = {}
    for (payload, (digest, _)), error in zip(pending.items(), errors, strict=True):
        if error is None:
            stored[payload] = digest
            cache[digest] = payload
    return stored


def _offload_messages(messages: Sequence[Any], store: BlobStore, cache: dict[str, str]) -> list[Any]:
    """Store inline binary payloads and return messages carrying blob references.

    Payloads that fail to store stay inline.
    """
    pending = _pending_blobs(messages)
    if not pending:
        return list(messages)
    try:
        errors = store.put(list(pending.values()))
    except Exception:  # noqa: BLE001 -- offload is best-effort; the payload stays inline
        logger.warning("Failed to offload binary content; keeping it inline", exc_info=True)
        return list(messages)
    return _stub_messages(messages, _stored_digests(pending, errors, cache))


async def _aoffload_messages(messages: Sequence[Any], store: BlobStore, cache: dict[str, str]) -> list[Any]:
    """Async version of `_offload_messages`."""
    pending = _pending_blobs(messages)
    if not pending:
        return list(messages)
    try:
        errors = await store.aput(list(pending.values()))
    except Exception:  # noqa: BLE001 -- offload is best-effort; the payload stays inline
        logger.warning("Failed to offload binary content; keeping it inline", exc_info=True)
        return list(messages)
    return _stub_messages(messages, _stored_digests(pending, errors, cache))


def _offload_tool_result(result: ToolMessage | Command, store: BlobStore, cache: dict[str, str]) -> ToolMessage | Command:
    """Apply `_offload_messages` to a tool result."""
    if isinstance(result, ToolMessage):
        return _offload_messages([result], store, cache)[0]
    if isinstance(result.update, dict) and isinstance(result.update.get("messages"), list):
        return replace(result, update={**result.update, "messages": _offload_messages(result.update["messages"], store, cache)})
    return result


async def _aoffload_tool_result(result: ToolMessage | Command, store: BlobStore, cache: dict[str, str]) -> ToolMessage | Command:
    """Async version of `_offload_tool_result`."""
    if isinstance(result, ToolMessage):
        return (await _aoffload_messages([result], store, cache))[0]
    if isinstance(result.update, dict) and isinstance(result.update.get("messages"), list):
        messages = await _aoffload_messages(result.update["messages"], store, cache)
        return replace(result, update={**result.update, "messages": messages})
    return result


def _history_candidates(state_messages: Sequence[AnyMessage], pending: Sequence[AnyMessage]) -> list[HumanMessage | ToolMessage]:
    """Collect human and tool messages, including imported history."""
    queued = {m.id: m for m in pending if isinstance(m, BaseMessage) and m.id is not None}
    candidates = (queued.get(m.id, m) for m in state_messages if isinstance(m, BaseMessage) and m.id is not None)
    return [m for m in candidates if isinstance(m, HumanMessage | ToolMessage)]


def _merge_replacements(pending: Sequence[Any], offloaded: Sequence[Any], candidates: Sequence[Any]) -> list[Any]:
    replaced = [new for new, old in zip(offloaded, candidates, strict=True) if new is not old]
    replaced_ids = {m.id for m in replaced}
    return [*(m for m in pending if getattr(m, "id", None) not in replaced_ids), *replaced]


def _offload_history_messages(state_messages: Sequence[Any], pending: Sequence[Any], store: BlobStore, cache: dict[str, str]) -> list[Any]:
    """Return `pending` plus stubbed replacements for human and tool media in state."""
    candidates = _history_candidates(state_messages, pending)
    return _merge_replacements(pending, _offload_messages(candidates, store, cache), candidates)


async def _aoffload_history_messages(state_messages: Sequence[Any], pending: Sequence[Any], store: BlobStore, cache: dict[str, str]) -> list[Any]:
    """Async version of `_offload_history_messages`."""
    candidates = _history_candidates(state_messages, pending)
    return _merge_replacements(pending, await _aoffload_messages(candidates, store, cache), candidates)


def _referenced_digests(messages: Sequence[BaseMessage]) -> list[str]:
    digests: dict[str, None] = {}
    for message in messages:
        if not isinstance(message.content, list):
            continue
        for block in message.content:
            ref = block.get(_BLOB_REF_KEY) if isinstance(block, dict) else None
            if isinstance(ref, str) and _DIGEST_RE.fullmatch(ref):
                digests[ref] = None
    return list(digests)


def _cached_payloads(digests: list[str], cache: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    payloads = {digest: payload for digest in digests if (payload := cache.get(digest)) is not None}
    return payloads, [digest for digest in digests if digest not in payloads]


def _accept_downloads(missing: list[str], contents: Sequence[bytes | None], payloads: dict[str, str], cache: dict[str, str]) -> None:
    for digest, content in zip(missing, contents, strict=False):
        # A store may be agent-writable (a sandbox filesystem), so verify before trusting it.
        if content is None or hashlib.sha256(content).hexdigest() != digest:
            continue
        payload = base64.b64encode(content).decode("ascii")
        cache[digest] = payload
        payloads[digest] = payload


def _message_has_refs(message: BaseMessage) -> bool:
    return isinstance(message.content, list) and any(isinstance(block, dict) and _BLOB_REF_KEY in block for block in message.content)


def _restore_payloads(messages: Sequence[AnyMessage], payloads: dict[str, str]) -> list[AnyMessage]:
    def hydrate(block: Any) -> Any:  # noqa: ANN401
        if not isinstance(block, dict) or _BLOB_REF_KEY not in block:
            return block
        ref = block[_BLOB_REF_KEY]
        payload = payloads.get(ref) if isinstance(ref, str) else None
        if payload is None:
            return {"type": "text", "text": _MISSING_BLOB_TEXT}
        return {key: value for key, value in block.items() if key != _BLOB_REF_KEY} | {"base64": payload}

    result = []
    for message in messages:
        if _message_has_refs(message):
            message = message.model_copy(update={"content": [hydrate(block) for block in message.content]})  # noqa: PLW2901
        result.append(message)
    return result


def _hydrate_tool_messages(messages: Sequence[AnyMessage], cache: dict[str, str]) -> list[AnyMessage]:
    """Restore media on demand from the enclosing filesystem tool wrapper."""
    store = _TOOL_BLOB_STORE.get()
    if store is None:
        return _restore_payloads(messages, cache)
    return _hydrate_messages(messages, store, dict(cache))


async def _ahydrate_tool_messages(messages: Sequence[AnyMessage], cache: dict[str, str]) -> list[AnyMessage]:
    """Async version of `_hydrate_tool_messages`."""
    store = _TOOL_BLOB_STORE.get()
    if store is None:
        return _restore_payloads(messages, cache)
    return await _ahydrate_messages(messages, store, dict(cache))


def _hydrate_messages(messages: Sequence[AnyMessage], store: BlobStore, cache: dict[str, str]) -> list[AnyMessage]:
    """Restore base64 payloads for blob references; unavailable blobs become a text notice."""
    if not any(_message_has_refs(message) for message in messages):
        return list(messages)
    payloads, missing = _cached_payloads(_referenced_digests(messages), cache)
    if missing:
        try:
            contents = store.get(missing)
        except Exception:  # noqa: BLE001 -- unavailable blobs degrade to a text notice
            logger.warning("Failed to load offloaded binary content", exc_info=True)
            contents = []
        _accept_downloads(missing, contents, payloads, cache)
    return _restore_payloads(messages, payloads)


async def _ahydrate_messages(messages: Sequence[AnyMessage], store: BlobStore, cache: dict[str, str]) -> list[AnyMessage]:
    """Async version of `_hydrate_messages`."""
    if not any(_message_has_refs(message) for message in messages):
        return list(messages)
    payloads, missing = _cached_payloads(_referenced_digests(messages), cache)
    if missing:
        try:
            contents = await store.aget(missing)
        except Exception:  # noqa: BLE001 -- unavailable blobs degrade to a text notice
            logger.warning("Failed to load offloaded binary content", exc_info=True)
            contents = []
        _accept_downloads(missing, contents, payloads, cache)
    return _restore_payloads(messages, payloads)
