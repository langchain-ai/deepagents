"""Content-addressed offload of inline media in human messages and tool results.

Binary blocks are written to `{artifacts_root}/blobs/<sha256>` and replaced in
state with a reference in the block's `extras`, under `deepagents_blob`. Model
requests are rehydrated from the backend. Initial input checkpoints can still
carry inline payloads.

To keep blobs somewhere other than the agent's default backend, route the
`blobs/` prefix to another backend with `CompositeBackend`.
"""

from __future__ import annotations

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

    from deepagents.backends.protocol import BackendProtocol, FileDownloadResponse

logger = logging.getLogger(__name__)

_BLOB_REF_KEY: Final = "deepagents_blob"
"""Key in a content block's `extras` holding the SHA-256 digest of an offloaded payload.

Stubs written before references moved to `extras` hold it at the top level of
the block; both are read.
"""

_EXTRAS_KEY: Final = "extras"

_MISSING_BLOB_TEXT: Final = (
    "[Binary content from earlier in this conversation is no longer available. Re-read or regenerate it if you still need it.]"
)

_BLOB_PAYLOADS_KEY: Final = "_blob_payloads"
"""Private, untracked state key mapping digests to base64 payloads for the current run."""

_DIGEST_RE: Final = re.compile(r"[0-9a-f]{64}")

_DATA_URL_RE: Final = re.compile(r"data:([\w.+-]+/[\w.+-]+);base64,(.*)", re.DOTALL)
"""A base64 `data:` URL, capturing its MIME type and payload."""

_TOOL_BLOB_STORE: ContextVar[tuple[BackendProtocol, str] | None] = ContextVar("_tool_blob_store", default=None)
"""Request-scoped blob storage for tools that explicitly need portable media."""


@contextmanager
def _tool_blob_store(backend: BackendProtocol | None, prefix: str) -> Iterator[None]:
    """Expose blob storage during tool execution without putting it in graph state."""
    token = _TOOL_BLOB_STORE.set((backend, prefix) if backend is not None else None)
    try:
        yield
    finally:
        _TOOL_BLOB_STORE.reset(token)


def _blob_path(prefix: str, digest: str) -> str:
    """Return the backend path for `digest` under `prefix`."""
    return f"{prefix}/{digest}"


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


def _with_ref(block: dict[str, Any], digest: str) -> dict[str, Any]:
    extras = block.get(_EXTRAS_KEY)
    extras = extras if isinstance(extras, dict) else {}
    return block | {_EXTRAS_KEY: {**extras, _BLOB_REF_KEY: digest}}


def _ref_holder(block: Any) -> dict[str, Any] | None:  # noqa: ANN401
    """Return the dict holding a block's blob reference: its `extras`, or the block itself for a legacy stub."""
    if not isinstance(block, dict):
        return None
    extras = block.get(_EXTRAS_KEY)
    if isinstance(extras, dict) and _BLOB_REF_KEY in extras:
        return extras
    return block if _BLOB_REF_KEY in block else None


def _without_ref(block: dict[str, Any]) -> dict[str, Any]:
    """Return `block` without its blob reference, dropping `extras` when nothing else is left in it."""
    rest = {key: value for key, value in block.items() if key not in {_BLOB_REF_KEY, _EXTRAS_KEY}}
    extras = block.get(_EXTRAS_KEY)
    if isinstance(extras, dict):
        extras = {key: value for key, value in extras.items() if key != _BLOB_REF_KEY}
    if extras:
        rest[_EXTRAS_KEY] = extras
    return rest


def _stub_block(block: dict[str, Any], digest: str, data_url_mime: str | None) -> dict[str, Any]:
    """Return `block` with its inline payload replaced by a reference to `digest`."""
    if data_url_mime is None:
        return _with_ref({key: value for key, value in block.items() if key != "base64"}, digest)
    if block.get("type") == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, dict) and "detail" in image_url:
            # Standard image blocks do not carry OpenAI's `detail` into the request, so keep the
            # `image_url` shape (minus the payload) and rebuild the data URL on rehydration.
            return _with_ref({"type": "image_url", "image_url": {"detail": image_url["detail"]}, "mime_type": data_url_mime}, digest)
        return _with_ref({"type": "image", "mime_type": data_url_mime}, digest)
    stub = {key: value for key, value in block.items() if key != "url"}
    stub.setdefault("mime_type", data_url_mime)
    return _with_ref(stub, digest)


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


def _offload_messages(messages: Sequence[Any], backend: BackendProtocol, prefix: str, cache: dict[str, str]) -> list[Any]:
    """Upload inline binary payloads and return messages carrying blob references.

    Payloads that fail to upload stay inline.
    """
    pending = _pending_blobs(messages)
    if not pending:
        return list(messages)
    try:
        responses = backend.upload_files([(_blob_path(prefix, digest), raw) for digest, raw in pending.values()])
    except Exception:  # noqa: BLE001 -- offload is best-effort; the payload stays inline
        logger.warning("Failed to offload binary content; keeping it inline", exc_info=True)
        return list(messages)
    return _stub_messages(messages, _stored_digests(pending, [r.error for r in responses], cache))


async def _aoffload_messages(messages: Sequence[Any], backend: BackendProtocol, prefix: str, cache: dict[str, str]) -> list[Any]:
    """Async version of `_offload_messages`."""
    pending = _pending_blobs(messages)
    if not pending:
        return list(messages)
    try:
        responses = await backend.aupload_files([(_blob_path(prefix, digest), raw) for digest, raw in pending.values()])
    except Exception:  # noqa: BLE001 -- offload is best-effort; the payload stays inline
        logger.warning("Failed to offload binary content; keeping it inline", exc_info=True)
        return list(messages)
    return _stub_messages(messages, _stored_digests(pending, [r.error for r in responses], cache))


def _offload_tool_result(result: ToolMessage | Command, backend: BackendProtocol, prefix: str, cache: dict[str, str]) -> ToolMessage | Command:
    """Apply `_offload_messages` to a tool result."""
    if isinstance(result, ToolMessage):
        return _offload_messages([result], backend, prefix, cache)[0]
    if isinstance(result.update, dict) and isinstance(result.update.get("messages"), list):
        return replace(result, update={**result.update, "messages": _offload_messages(result.update["messages"], backend, prefix, cache)})
    return result


async def _aoffload_tool_result(result: ToolMessage | Command, backend: BackendProtocol, prefix: str, cache: dict[str, str]) -> ToolMessage | Command:
    """Async version of `_offload_tool_result`."""
    if isinstance(result, ToolMessage):
        return (await _aoffload_messages([result], backend, prefix, cache))[0]
    if isinstance(result.update, dict) and isinstance(result.update.get("messages"), list):
        messages = await _aoffload_messages(result.update["messages"], backend, prefix, cache)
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


def _offload_history_messages(
    state_messages: Sequence[Any], pending: Sequence[Any], backend: BackendProtocol, prefix: str, cache: dict[str, str]
) -> list[Any]:
    """Return `pending` plus stubbed replacements for human and tool media in state."""
    candidates = _history_candidates(state_messages, pending)
    return _merge_replacements(pending, _offload_messages(candidates, backend, prefix, cache), candidates)


async def _aoffload_history_messages(
    state_messages: Sequence[Any], pending: Sequence[Any], backend: BackendProtocol, prefix: str, cache: dict[str, str]
) -> list[Any]:
    """Async version of `_offload_history_messages`."""
    candidates = _history_candidates(state_messages, pending)
    return _merge_replacements(pending, await _aoffload_messages(candidates, backend, prefix, cache), candidates)


def _referenced_digests(messages: Sequence[BaseMessage]) -> list[str]:
    digests: dict[str, None] = {}
    for message in messages:
        if not isinstance(message.content, list):
            continue
        for block in message.content:
            holder = _ref_holder(block)
            ref = holder.get(_BLOB_REF_KEY) if holder is not None else None
            if isinstance(ref, str) and _DIGEST_RE.fullmatch(ref):
                digests[ref] = None
    return list(digests)


def _cached_payloads(digests: list[str], cache: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    payloads = {digest: payload for digest in digests if (payload := cache.get(digest)) is not None}
    return payloads, [digest for digest in digests if digest not in payloads]


def _accept_downloads(missing: list[str], responses: Sequence[FileDownloadResponse], payloads: dict[str, str], cache: dict[str, str]) -> None:
    for digest, response in zip(missing, responses, strict=False):
        # Blobs live on an agent-writable filesystem, so verify before trusting them.
        if response.error is not None or response.content is None or hashlib.sha256(response.content).hexdigest() != digest:
            continue
        payload = base64.b64encode(response.content).decode("ascii")
        cache[digest] = payload
        payloads[digest] = payload


def _message_has_refs(message: BaseMessage) -> bool:
    return isinstance(message.content, list) and any(_ref_holder(block) is not None for block in message.content)


def _restore_payloads(messages: Sequence[AnyMessage], payloads: dict[str, str]) -> list[AnyMessage]:
    def hydrate(block: Any) -> Any:  # noqa: ANN401
        holder = _ref_holder(block)
        if holder is None:
            return block
        ref = holder[_BLOB_REF_KEY]
        payload = payloads.get(ref) if isinstance(ref, str) else None
        if payload is None:
            return {"type": "text", "text": _MISSING_BLOB_TEXT}
        restored = _without_ref(block)
        if restored.get("type") == "image_url" and isinstance(restored.get("image_url"), dict):
            mime_type = restored.pop("mime_type", "application/octet-stream")
            return restored | {"image_url": {**restored["image_url"], "url": f"data:{mime_type};base64,{payload}"}}
        return restored | {"base64": payload}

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
    backend, prefix = store
    return _hydrate_messages(messages, backend, prefix, dict(cache))


async def _ahydrate_tool_messages(messages: Sequence[AnyMessage], cache: dict[str, str]) -> list[AnyMessage]:
    """Async version of `_hydrate_tool_messages`."""
    store = _TOOL_BLOB_STORE.get()
    if store is None:
        return _restore_payloads(messages, cache)
    backend, prefix = store
    return await _ahydrate_messages(messages, backend, prefix, dict(cache))


def _hydrate_messages(messages: Sequence[AnyMessage], backend: BackendProtocol, prefix: str, cache: dict[str, str]) -> list[AnyMessage]:
    """Restore base64 payloads for blob references; unavailable blobs become a text notice."""
    if not any(_message_has_refs(message) for message in messages):
        return list(messages)
    payloads, missing = _cached_payloads(_referenced_digests(messages), cache)
    if missing:
        try:
            responses = backend.download_files([_blob_path(prefix, digest) for digest in missing])
        except Exception:  # noqa: BLE001 -- unavailable blobs degrade to a text notice
            logger.warning("Failed to load offloaded binary content", exc_info=True)
            responses = []
        _accept_downloads(missing, responses, payloads, cache)
    return _restore_payloads(messages, payloads)


async def _ahydrate_messages(messages: Sequence[AnyMessage], backend: BackendProtocol, prefix: str, cache: dict[str, str]) -> list[AnyMessage]:
    """Async version of `_hydrate_messages`."""
    if not any(_message_has_refs(message) for message in messages):
        return list(messages)
    payloads, missing = _cached_payloads(_referenced_digests(messages), cache)
    if missing:
        try:
            responses = await backend.adownload_files([_blob_path(prefix, digest) for digest in missing])
        except Exception:  # noqa: BLE001 -- unavailable blobs degrade to a text notice
            logger.warning("Failed to load offloaded binary content", exc_info=True)
            responses = []
        _accept_downloads(missing, responses, payloads, cache)
    return _restore_payloads(messages, payloads)
