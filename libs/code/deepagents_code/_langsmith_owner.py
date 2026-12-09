"""Resolve the LangSmith user who owns this session's traces.

Traces often go through a shared, write-only tracing key, so LangSmith records
that key rather than the person running dcode. Stamping the person's
`ls_user_id` as root-run metadata lets a LangSmith access policy grant each
user read access to only their own traces (for example, a `runs:read` grant
conditioned on `root_run_metadata` `owner_ls_user_id` equal to
`${user.ls_user_id}`).

The value is best-effort attribution, not authentication: someone who stamps
another user's ID only exposes their own traces to that user.
"""

from __future__ import annotations

import logging
import threading
import uuid

logger = logging.getLogger(__name__)

OWNER_METADATA_KEY = "owner_ls_user_id"
"""Trace metadata key holding the session owner's LangSmith user ID."""

_LOOKUP_TIMEOUT_SECONDS = 2.0
"""Max seconds to wait for the whole lookup so tracing never stalls a turn."""

_cache: dict[tuple[tuple[str, str | None], ...], str | None] = {}
_cache_lock = threading.Lock()


def resolve_owner_ls_user_id() -> str | None:
    """Return the LangSmith user ID of the person running dcode, if known.

    Tries the tracing key first, then any different personal key the user set
    in the canonical `LANGSMITH_API_KEY`/`LANGCHAIN_API_KEY` variables (launch
    shell or project `.env`), so a user who traces through a shared
    `DEEPAGENTS_CODE_LANGSMITH_API_KEY` is still identified. A personal key is
    only sent to the endpoint configured beside it, never to the agent's
    tracing endpoint. Each outcome, including failures and timeouts, is cached
    per key set for the process lifetime, so at most one lookup ever runs.

    Returns:
        The user's `ls_user_id`, or `None` when tracing is off, no key belongs
            to a user, or LangSmith cannot be reached.
    """
    from deepagents_code.config import get_langsmith_project_name

    if not get_langsmith_project_name():
        return None
    keys = _candidate_api_keys()
    if not keys:
        return None
    with _cache_lock:
        if keys in _cache:
            return _cache[keys]
    owner = _lookup_with_timeout(keys)
    with _cache_lock:
        _cache[keys] = owner
    return owner


def _candidate_api_keys() -> tuple[tuple[str, str | None], ...]:
    """Return distinct `(api_key, endpoint)` pairs to try, tracing key first.

    The tracing key has no explicit endpoint, so the SDK uses the tracing
    endpoint for it, as tracing does. Personal keys keep their own endpoint.
    """
    from deepagents_code.config import user_langsmith_api_keys
    from deepagents_code.model_config import resolve_env_var

    candidates: list[tuple[str, str | None]] = []
    tracing_key = resolve_env_var("LANGSMITH_API_KEY") or resolve_env_var(
        "LANGCHAIN_API_KEY"
    )
    if tracing_key and tracing_key.strip():
        candidates.append((tracing_key.strip(), None))
    candidates += user_langsmith_api_keys()
    return tuple(dict.fromkeys(candidates))


def _lookup_with_timeout(keys: tuple[tuple[str, str | None], ...]) -> str | None:
    """Run `_lookup` in a daemon thread, giving up after the timeout.

    Returns:
        The looked-up user ID, or `None` on failure or timeout.
    """
    result: str | None = None
    done = threading.Event()

    def _run() -> None:
        nonlocal result
        try:
            result = _lookup(keys)
        finally:
            done.set()

    threading.Thread(target=_run, daemon=True).start()
    if not done.wait(_LOOKUP_TIMEOUT_SECONDS):
        logger.debug("Timed out resolving the LangSmith trace owner")
        return None
    return result


def _lookup(keys: tuple[tuple[str, str | None], ...]) -> str | None:
    """Return the first user ID LangSmith reports for one of `keys`."""
    try:
        from langsmith import Client
    except ImportError:
        return None
    for key, api_url in keys:
        try:
            response = Client(api_key=key, api_url=api_url).request_with_retries(
                "GET", "/me/ls_user_id"
            )
            owner = str(uuid.UUID(str(response.json())))
        except Exception:  # Service keys 403/404; owner is optional
            logger.debug("LangSmith key has no user ID", exc_info=True)
            continue
        return owner
    return None
