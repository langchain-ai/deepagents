"""The choice to trace dcode with the user's LangSmith browser sign-in.

Being signed in to LangSmith does not, on its own, make dcode trace: the same
session is left behind by `langsmith auth login`, for reasons that have nothing
to do with dcode. Tracing with a sign-in is on only once the user chooses it in
dcode, in `/auth` or with `dcode auth login`. That choice is a marker entry in
dcode's credential store, with no secret in it.

A stored LangSmith API key takes the same slot, and is the credential the
LangSmith SDK would use anyway, so nothing here ever replaces or removes one.
"""

from __future__ import annotations

from deepagents_code import auth_store
from deepagents_code.model_config import LANGSMITH_SERVICE


class StoredApiKeyError(RuntimeError):
    """A stored LangSmith API key is in use, so the sign-in cannot take over."""


def is_on() -> bool:
    """Return whether the user chose to trace dcode with their sign-in.

    An unreadable credential store counts as "no"; the surfaces that list
    credentials report that problem themselves.
    """
    try:
        return auth_store.uses_sign_in(LANGSMITH_SERVICE)
    except RuntimeError:
        return False


def turn_on() -> tuple[str, ...]:
    """Record the choice to trace dcode with the sign-in.

    Returns:
        Warnings from writing the credential store, for the caller to show.

    Raises:
        StoredApiKeyError: If a LangSmith API key is stored. It is left alone.
        RuntimeError: If the credential store cannot be read or written.
    """  # noqa: DOC502 - `RuntimeError` re-raised from `auth_store`
    if auth_store.get_stored_key(LANGSMITH_SERVICE) is not None:
        msg = "A stored LangSmith API key is in use."
        raise StoredApiKeyError(msg)
    return auth_store.set_sign_in(LANGSMITH_SERVICE).warnings


def turn_off() -> tuple[str, ...]:
    """Forget the choice to trace dcode with the sign-in.

    Removes only that choice: an API key stored for LangSmith stays.

    Returns:
        Warnings from writing the credential store, for the caller to show.

    Raises:
        RuntimeError: If the credential store cannot be read or written.
    """  # noqa: DOC502 - `RuntimeError` re-raised from `auth_store`
    if not auth_store.uses_sign_in(LANGSMITH_SERVICE):
        return ()
    return auth_store.delete_stored_key(LANGSMITH_SERVICE).warnings
