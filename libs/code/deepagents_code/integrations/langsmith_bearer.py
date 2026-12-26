"""Use a LangSmith browser sign-in with a service that trusts LangSmith.

A service behind LangSmith's sign-in, such as Robin, takes the session's access
token as a bearer credential. This module is the one place that hands that
credential out, so `langsmith_sign_in` can keep its promise never to return a
token.

Security notes:

- The value returned by `authorization` is a credential. Send it only to a
    service the user chose, and never log it or put it in an error message.
- Renewal is left to the LangSmith SDK. LangSmith rotates refresh tokens and
    ends a session whose old refresh token is used again, so the token is only
    ever renewed by the SDK, under the lock it shares with every other process
    that reads the profile file.
- Only a browser sign-in is handed out. A profile set up with an API key
    yields nothing: an API key is not a credential for other services.
- A session is a sign-in with one LangSmith. The profile behind it can be
    signed in to another while the session is in use, so the profile is checked
    each time and a credential for any other LangSmith is never returned.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from deepagents_code.integrations.langsmith_sign_in import (
    LangSmithSignInError,
    same_langsmith,
)

if TYPE_CHECKING:
    from deepagents_code.integrations.langsmith_sign_in import LangSmithSession

_BEARER = "Bearer "


def authorization(session: LangSmithSession) -> str:
    """Return the `Authorization` header value for a browser sign-in.

    Renews the session first when it is about to expire, which can take a
    network round trip. Call it off the event loop.

    Args:
        session: The sign-in to use, as `langsmith_sign_in` reports it.

    Returns:
        A `Bearer ...` value. Treat it as a secret.

    Raises:
        LangSmithSignInError: If the sign-in has ended, could not be renewed,
            is now with another LangSmith, or the installed LangSmith SDK
            cannot read it.
    """
    profiles = _sdk_profiles()
    try:
        config = profiles.load_profile_client_config(profile=session.profile)
        moved = not same_langsmith(config.api_url, session.api_url)
        headers = (
            {}
            if moved
            else profiles.ProfileAuth(
                config, api_key_header="x-api-key"
            ).get_auth_headers()
        )
    except Exception as exc:  # the SDK's own error types are not public
        msg = "Could not renew the LangSmith sign-in. Sign in again."
        raise LangSmithSignInError(msg) from exc
    if moved:
        # Whoever uses this session was only ever cleared to send it the
        # sign-in for the LangSmith it names.
        msg = "The LangSmith sign-in is now with another LangSmith. Sign in again."
        raise LangSmithSignInError(msg)
    value = headers.get("Authorization", "")
    if not value.startswith(_BEARER) or not value.removeprefix(_BEARER).strip():
        msg = "The LangSmith sign-in has ended. Sign in again."
        raise LangSmithSignInError(msg)
    return value


def _sdk_profiles() -> Any:  # noqa: ANN401  # the SDK module has no public type
    """Return the LangSmith SDK's profile support.

    The SDK has no public way to read a profile's sign-in, so this reaches for
    the module its own client uses, the same way `config` reads a profile. It
    is looked up by attribute so an SDK without it fails here with a clear
    message instead of at import.

    Raises:
        LangSmithSignInError: If the installed SDK has no profile support.
    """
    try:
        profiles = getattr(importlib.import_module("langsmith.client"), "_profiles")  # noqa: B009  # see docstring
    except (ImportError, AttributeError) as exc:
        msg = "The installed LangSmith SDK cannot use a browser sign-in. Update it."
        raise LangSmithSignInError(msg) from exc
    return profiles


__all__ = ["authorization"]
