"""Token counting for context audits: OpenAI's tokenizer when available.

`tiktoken` comes with `langchain-openai`. Its first use downloads the encoding,
so callers either load it off the event loop or let it load in the background,
and fall back to the four-characters-per-token estimate until it is ready or
if it fails.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

OPENAI_ENCODING = "o200k_base"
"""Encoding of the OpenAI models dcode supports."""

_LOAD_TIMEOUT = 30.0
"""Seconds a blocking caller waits for a load already in progress."""

_lock = threading.Lock()
_loaded = threading.Event()
_started = False
_encoder: Any = None


def _load() -> None:
    global _encoder  # noqa: PLW0603  # process-wide encoder cache
    try:
        import tiktoken

        _encoder = tiktoken.get_encoding(OPENAI_ENCODING)
    except Exception:
        logger.debug("Could not load the %s encoding", OPENAI_ENCODING, exc_info=True)
    finally:
        _loaded.set()


def openai_encoder(*, wait: bool) -> Any:  # noqa: ANN401  # tiktoken is optional
    """Return the OpenAI encoder, or `None` while it loads or if it can't.

    Args:
        wait: Load in the calling thread. Otherwise start loading in the
            background and return `None` until it is ready.

    Returns:
        A `tiktoken.Encoding`, or `None`.
    """
    global _started  # process-wide encoder cache
    with _lock:
        start, _started = not _started, True
    if start:
        if wait:
            _load()
        else:
            threading.Thread(target=_load, name="tiktoken-load", daemon=True).start()
    if wait:
        _loaded.wait(_LOAD_TIMEOUT)
    return _encoder if _loaded.is_set() else None


def openai_token_counter(encoder: Any) -> Callable[[str], int]:  # noqa: ANN401
    """Return a function that counts tokens with `encoder`.

    Returns:
        A counter that treats special-token text as ordinary text.
    """
    return lambda text: len(encoder.encode(text, disallowed_special=()))


def token_counter(provider: str | None) -> Callable[[str], int] | None:
    """Return an exact counter for `provider`, or `None` to estimate.

    Blocks while the encoder loads, so call it off the event loop.

    Returns:
        A counter for OpenAI when its encoder loads, else `None`.
    """
    if provider != "openai":
        return None
    encoder = openai_encoder(wait=True)
    return None if encoder is None else openai_token_counter(encoder)
