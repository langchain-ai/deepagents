"""Turn an exception that ended a turn into an ACP error the client can show."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from acp.exceptions import RequestError
from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
)

_MAX_MESSAGE_CHARS = 1000
# LangGraph notes which graph task raised; it names an internal node, not the cause.
_LANGGRAPH_TASK_NOTE = "During task with name "

# Names follow claude-agent-acp's `errorKind` where it has one.
_ERROR_KINDS: tuple[tuple[type[ModelError], str], ...] = (
    (ModelAuthenticationError, "authentication_failed"),
    (ModelPermissionDeniedError, "permission_denied"),
    (ContextOverflowError, "context_overflow"),
    (ModelInvalidRequestError, "invalid_request"),
    (ModelNotFoundError, "model_not_found"),
    (ModelRateLimitError, "rate_limit"),
    (ModelAPIError, "server_error"),
    (ModelConnectionError, "connection_error"),
    (ModelTimeoutError, "timeout"),
)

_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s'\"<>()\[\]{}]+", re.IGNORECASE)
_BEARER = re.compile(r"\b(bearer\s+)[^\s'\",;]+", re.IGNORECASE)
_SECRET_PAIR = re.compile(
    r"(?<![a-z0-9])((?:x-)?(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|"
    r"authorization)\b['\"]?\s*[=:]\s*['\"]?(?:(?:basic|digest|token)\s+)?)"
    r"(?!bearer\b|\[redacted\])[^\s'\",;&)]+",
    re.IGNORECASE,
)
_KEY_SHAPES = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}|lsv2_[a-z]{2}_[A-Za-z0-9_]{20,})"
)


def turn_error(exc: Exception) -> RequestError:
    """Build the `-32603` error for a turn that failed, keeping the cause readable.

    The SDK's own fallback sends a bare "Internal error" and puts the full,
    unredacted exception text in `data`, so clients that show only `message`
    hide the cause while client transcripts keep any secret in it. Only the
    client-facing error is redacted; the server log keeps the full traceback.
    """
    name = type(exc).__name__
    data = {"errorType": name}
    kind = _error_kind(exc)
    if kind is not None:
        data["errorKind"] = kind
    return RequestError(-32603, f"Internal error: {name}: {_describe(exc)}", data)


def _error_kind(exc: Exception) -> str | None:
    return next((kind for cls, kind in _ERROR_KINDS if isinstance(exc, cls)), None)


def _describe(exc: Exception) -> str:
    notes = [str(note) for note in getattr(exc, "__notes__", ())]
    parts = [str(exc), *(note for note in notes if not note.startswith(_LANGGRAPH_TASK_NOTE))]
    text = " ".join(" ".join(parts).split()) or "no details"
    text = redact(text)
    if len(text) > _MAX_MESSAGE_CHARS:
        text = text[: _MAX_MESSAGE_CHARS - 1].rstrip() + "…"
    return text


def redact(text: str) -> str:
    """Remove credentials that provider errors are known to echo back."""
    text = _URL.sub(_url_origin, text)
    text = _BEARER.sub(r"\1[redacted]", text)
    text = _SECRET_PAIR.sub(r"\1[redacted]", text)
    return _KEY_SHAPES.sub("[redacted]", text)


def _url_origin(match: re.Match[str]) -> str:
    """Keep only scheme and host: paths and queries can carry keys and tokens."""
    try:
        parts = urlsplit(match.group())
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "[url]"
    return f"{parts.scheme}://{host}{port}" if host else "[url]"
