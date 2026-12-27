"""Browser sign-in to LangSmith, shared with the LangSmith SDK and CLI.

Runs the OAuth device flow against LangSmith and keeps the result in the
LangSmith profile file (`~/.langsmith/config.json`). The LangSmith SDK and the
`langsmith` CLI read that same file, so signing in from any of them covers all
of them, and the SDK renews the session from then on.

Security notes:

- Nothing here logs, prints, or returns a token. Callers get a
    `LangSmithSession`, which only says where the session is for.
- The profile file is written with owner-only permissions and replaced
    atomically, so a crash cannot leave a half-written credential behind.
- Tokens are only ever sent to the deployment the user is signing in to. Its
    advertised endpoints are ignored unless they are on that same host.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import webbrowser
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from collections.abc import Iterator

    import httpx2

logger = logging.getLogger(__name__)


def _httpx2() -> Any:  # noqa: ANN401  # lazy module reference
    """Return `httpx2`, importing it only when a network sign-in call runs."""
    module = globals().get("httpx2")
    if module is None:
        import httpx2 as loaded

        globals()["httpx2"] = loaded
        return loaded
    return module


def __getattr__(name: str) -> Any:  # noqa: ANN401  # PEP 562 lazy attribute
    if name == "httpx2":
        return _httpx2()
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


DEFAULT_API_URL = "https://api.smith.langchain.com"
"""LangSmith's US cloud API, used when nothing else names a deployment."""

_CLIENT_ID = "langsmith-cli"
"""The public OAuth client the LangSmith SDK renews profile sessions as.

A session has to be issued to this client, or the SDK could not renew it.
"""

_DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
_METADATA_PATH = "/.well-known/oauth-authorization-server"
_TIMEOUT = 15.0
"""Seconds allowed for any single request to LangSmith."""

_DEFAULT_CODE_LIFETIME = 600
"""Seconds a sign-in code is assumed to last when LangSmith does not say."""

_DEFAULT_POLL_INTERVAL = 5
_SLOW_DOWN_STEP = 5
"""Seconds added between polls each time LangSmith asks for fewer of them."""

_ENDPOINT_ENV_VARS = ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT")
"""Where the LangSmith SDK is told to send requests, in the order it reads them."""

_PROFILE_KEY_SETTINGS = ("api_key", "api_key_env", "api_key_cmd", "secret_store")
"""Profile settings that make LangSmith's tools use an API key, not a sign-in."""

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_API_VERSION_SUFFIX = "/api/v1"
"""Path ending a LangSmith API URL may carry that the sign-in service lacks."""

_API_MOUNT = "/api"
"""Where a self-hosted LangSmith serves its API, sign-in service included."""

_LOCK_WAIT = 20.0
"""Seconds to wait for another program to finish renewing a session.

Longer than the LangSmith SDKs let a renewal hold their lock before treating
it as abandoned.
"""


class LangSmithSignInError(RuntimeError):
    """Raised when signing in to or out of LangSmith cannot be completed."""


@dataclass(frozen=True)
class LangSmithSession:
    """Where a browser sign-in is for. Never carries a token."""

    profile: str
    """Name of the LangSmith profile that holds the session."""

    api_url: str
    """API URL of the LangSmith deployment the session is with."""

    workspace_id: str | None = None
    """Workspace the session was opened in, when LangSmith reported one."""


class SignInInteraction:
    """How a sign-in shows the user what to do.

    The default prints to stdout, which suits the command line. The Textual
    app overrides `show_code` to render the same thing in a screen.
    """

    async def show_code(  # noqa: PLR6301  # override hook; `self` matters in subclasses
        self,
        url: str,
        code: str,
        *,
        opened_in_browser: bool,
    ) -> None:
        """Show the page to visit and the code to confirm there.

        Called once, after the browser was asked to open and before waiting
        for the user to approve.

        Args:
            url: Page where the user approves the sign-in.
            code: Short code that page shows, so the user can check it matches.
            opened_in_browser: Whether a browser was launched on `url`. When
                `False` the user has to open it themselves.
        """
        lead = "Opened your browser to" if opened_in_browser else "Open this page"
        print(f"\n{lead}: {url}\n\nConfirm this code there: {code}\n")  # noqa: T201
        print("Waiting for you to approve...")  # noqa: T201


@dataclass(frozen=True)
class _Endpoints:
    """The parts of a deployment's sign-in service this module talks to."""

    issuer: str
    device: str
    token: str
    revoke: str


@dataclass(frozen=True)
class _DeviceCode:
    """A pending sign-in the user has yet to approve."""

    secret: str
    """Value this process trades for the session. Never shown."""

    code: str
    url: str
    lifetime: int
    interval: int


def profile_path() -> Path:
    """Return the LangSmith profile file, honoring `LANGSMITH_CONFIG_FILE`."""
    override = os.environ.get("LANGSMITH_CONFIG_FILE", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".langsmith" / "config.json"


def get_session() -> LangSmithSession | None:
    """Return the browser sign-in held by the active LangSmith profile.

    Returns:
        The session, or `None` when the profile holds no browser sign-in or
            the profile file cannot be read.
    """
    try:
        config = _read_profiles()
    except LangSmithSignInError:
        logger.warning("Could not read the LangSmith profile file", exc_info=True)
        return None
    name = _active_profile(config)
    return _session_in(name, _profile(config, name))


def find_session(api_url: str) -> LangSmithSession | None:
    """Return a browser sign-in for one LangSmith, whichever profile holds it.

    For a service that names the LangSmith it trusts. The active profile is
    preferred; otherwise any profile signed in to that LangSmith will do, so
    someone who keeps several does not have to switch between them first.

    Args:
        api_url: API URL of the LangSmith the session must be with.

    Returns:
        The session, or `None` when no profile is signed in there or the
            profile file cannot be read.
    """
    try:
        config = _read_profiles()
    except LangSmithSignInError:
        logger.warning("Could not read the LangSmith profile file", exc_info=True)
        return None
    profiles = config.get("profiles")
    names = (
        [name for name in profiles if isinstance(name, str)]
        if isinstance(profiles, dict)
        else []
    )
    active = _active_profile(config)
    wanted = _same_deployment(api_url)
    for name in sorted(names, key=lambda name: name != active):
        session = _session_in(name, _profile(config, name))
        if session is not None and _same_deployment(session.api_url) == wanted:
            return session
    return None


def _session_in(name: str, profile: dict[str, Any]) -> LangSmithSession | None:
    """Return the browser sign-in `profile` holds, if it holds one."""
    if not _refresh_token(profile) and not _text(_oauth(profile), "access_token"):
        return None
    return LangSmithSession(
        profile=name,
        api_url=_text(profile, "api_url") or DEFAULT_API_URL,
        workspace_id=_text(profile, "workspace_id") or None,
    )


def same_langsmith(api_url: str | None, other: str | None) -> bool:
    """Tell whether two API URLs name one LangSmith, however each is spelled.

    Args:
        api_url: An API URL. `None` or empty means LangSmith's own.
        other: Another, read the same way.

    Returns:
        Whether a credential for one is a credential for the other.
    """
    return _same_deployment(api_url or DEFAULT_API_URL) == _same_deployment(
        other or DEFAULT_API_URL
    )


def _same_deployment(api_url: str) -> str:
    """Return `api_url` in a form equal for every spelling of one deployment."""
    cleaned = api_url.strip().rstrip("/").lower()
    for suffix in (_API_VERSION_SUFFIX, _API_MOUNT):
        cleaned = cleaned.removesuffix(suffix)
    return cleaned


async def sign_in(
    interaction: SignInInteraction | None = None,
    *,
    api_url: str | None = None,
    open_browser: bool = True,
) -> LangSmithSession:
    """Sign in to LangSmith through the browser and remember the session.

    Args:
        interaction: How to show the user the page and code. Prints to stdout
            when `None`.
        api_url: LangSmith deployment to sign in to. Defaults to
            `default_api_url()`.
        open_browser: Whether to launch a browser on the approval page.

    Returns:
        The session that was stored.

    Raises:
        LangSmithSignInError: If LangSmith cannot be reached, the user declines
            or lets the code expire, or the session cannot be stored.
    """  # noqa: DOC502 - raised by the helpers this delegates to
    target = _checked_api_url(api_url or default_api_url())
    await asyncio.to_thread(_check_profile_can_hold_a_session)
    ui = interaction or SignInInteraction()
    async with _httpx2().AsyncClient(timeout=_TIMEOUT) as http:
        endpoints = await _discover(http, target)
        pending = await _request_code(http, endpoints)
        opened = open_browser and await asyncio.to_thread(_open_browser, pending.url)
        await ui.show_code(pending.url, pending.code, opened_in_browser=opened)
        token = await _await_approval(http, endpoints, pending)
    return await asyncio.to_thread(_remember, target, endpoints.issuer, token)


async def sign_out() -> bool:
    """End the active profile's browser sign-in.

    Asks LangSmith to revoke the session, then forgets it locally. Forgetting
    does not depend on reaching LangSmith, so this works offline. The
    `langsmith` CLI and SDK share the profile, so they are signed out too.

    Returns:
        Whether there was a session to end.

    Raises:
        LangSmithSignInError: If the profile file cannot be read or rewritten.
    """  # noqa: DOC502 - raised by the profile helpers
    config = await asyncio.to_thread(_read_profiles)
    name = _active_profile(config)
    profile = _profile(config, name)
    if "oauth" not in profile:
        return False
    await _revoke(profile)
    return await asyncio.to_thread(_forget, name)


def default_api_url() -> str:
    """Return the LangSmith a sign-in is for when the caller names none.

    Follows the LangSmith SDK, so the session ends up where the SDK will use
    it: `LANGSMITH_ENDPOINT` (or `LANGCHAIN_ENDPOINT`) when set, then the
    active profile's deployment, then the US cloud.
    """
    for variable in _ENDPOINT_ENV_VARS:
        configured = os.environ.get(variable, "").strip()
        if configured:
            return configured
    try:
        config = _read_profiles()
    except LangSmithSignInError:
        return DEFAULT_API_URL
    profile = _profile(config, _active_profile(config))
    return _text(profile, "api_url") or DEFAULT_API_URL


def _check_profile_can_hold_a_session() -> None:
    """Refuse a sign-in the active profile's own API key would override.

    LangSmith's tools use a profile's API key in preference to its sign-in. A
    session stored next to a key would be ignored, and because signing in also
    sets the profile's deployment, the key would start going to a deployment it
    may not be for. Removing someone's key is not this module's call, so the
    sign-in is refused before the browser opens.

    Raises:
        LangSmithSignInError: If the active profile is set up with an API key,
            or the profile file cannot be read.
    """
    config = _read_profiles()
    name = _active_profile(config)
    profile = _profile(config, name)
    if not any(profile.get(setting) for setting in _PROFILE_KEY_SETTINGS):
        return
    msg = (
        f'The LangSmith profile "{name}" is set up with an API key, which '
        "LangSmith's tools use instead of a sign-in. Remove the key from "
        f"{profile_path()}, or pick another profile with LANGSMITH_PROFILE, then "
        "sign in again."
    )
    raise LangSmithSignInError(msg)


def _checked_api_url(api_url: str) -> str:
    """Return `api_url` tidied, refusing one a token must not be sent to.

    Raises:
        LangSmithSignInError: If the URL is not HTTPS (plain HTTP is allowed
            only for a deployment on this machine) or carries credentials.
    """
    cleaned = api_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    local = parts.scheme == "http" and parts.hostname in _LOOPBACK_HOSTS
    if not parts.hostname or parts.username or parts.password:
        msg = f"Not a LangSmith API URL: {api_url!r}."
        raise LangSmithSignInError(msg)
    if parts.scheme != "https" and not local:
        msg = f"Refusing to sign in over an insecure connection: {cleaned}."
        raise LangSmithSignInError(msg)
    return cleaned


async def _discover(http: httpx2.AsyncClient, api_url: str) -> _Endpoints:
    """Find a deployment's sign-in endpoints.

    Asks the deployment where they are and falls back to LangSmith's standard
    paths when it does not say, or names another host.

    Looks where the LangSmith SDK looks when it renews the session, and in its
    order, so the two settle on the same endpoints: a session signed in at one
    place and renewed at another would stop working when its first token ran
    out.

    Returns:
        The endpoints to use for this deployment.
    """
    given = api_url.removesuffix(_API_VERSION_SUFFIX)
    origin = given.removesuffix(_API_MOUNT)
    for base in dict.fromkeys((given, f"{origin}{_API_MOUNT}", origin)):
        for url in _metadata_urls(base):
            advertised = await _advertised(http, url, base)
            if advertised is not None:
                return advertised
    # A self-hosted LangSmith serves its sign-in under `/api`, so an address
    # that names that mount keeps it.
    return _standard_endpoints(given)


def _metadata_urls(base: str) -> list[str]:
    """List where a deployment at `base` may describe its sign-in.

    Returns:
        The address the standard gives (RFC 8414 puts the well-known part
            before the deployment's path), then the one with it after the
            path, which deployments commonly serve too. One address when
            `base` has no path.
    """
    parts = urlsplit(base)
    inserted = urlunsplit(
        (parts.scheme, parts.netloc, f"{_METADATA_PATH}{parts.path}", "", "")
    )
    return list(dict.fromkeys((inserted, f"{base}{_METADATA_PATH}")))


def _standard_endpoints(issuer: str) -> _Endpoints:
    """Return the endpoints at LangSmith's standard paths under `issuer`."""
    return _Endpoints(
        issuer=issuer,
        device=f"{issuer}/oauth/device/code",
        token=f"{issuer}/oauth/token",
        revoke=f"{issuer}/oauth/revoke",
    )


async def _advertised(
    http: httpx2.AsyncClient, url: str, base: str
) -> _Endpoints | None:
    """Return the endpoints `base` advertises at `url`, if it describes itself.

    Returns:
        The advertised endpoints, or `None` when `base` does not publish them
            there, publishes them for a different issuer, or points off its
            own host.
    """
    try:
        response = await http.get(url)
        document = response.json() if response.is_success else None
    except _httpx2().HTTPError, ValueError:
        return None
    if not isinstance(document, dict):
        return None
    if _text(document, "issuer").rstrip("/") != base:
        return None
    standard = _standard_endpoints(base)
    found = _Endpoints(
        issuer=base,
        device=_text(document, "device_authorization_endpoint") or standard.device,
        token=_text(document, "token_endpoint") or standard.token,
        revoke=_text(document, "revocation_endpoint") or standard.revoke,
    )
    host = urlsplit(base).netloc
    same_host = all(
        urlsplit(url).netloc == host and urlsplit(url).scheme == urlsplit(base).scheme
        for url in (found.device, found.token, found.revoke)
    )
    return found if same_host else None


async def _request_code(http: httpx2.AsyncClient, endpoints: _Endpoints) -> _DeviceCode:
    """Start a sign-in.

    Returns:
        The pending sign-in, with the code the user has to approve.

    Raises:
        LangSmithSignInError: If LangSmith cannot be reached or answers with
            something other than a usable code.
    """
    host = urlsplit(endpoints.issuer).netloc
    try:
        response = await http.post(
            endpoints.device,
            data={"client_id": _CLIENT_ID, "resource": endpoints.issuer},
        )
        response.raise_for_status()
        body = response.json()
    except (_httpx2().HTTPError, ValueError) as exc:
        msg = f"Could not start a LangSmith sign-in with {host}."
        raise LangSmithSignInError(msg) from exc
    pending = _device_code(body) if isinstance(body, dict) else None
    if pending is None:
        msg = f"{host} did not offer a way to sign in from a terminal."
        raise LangSmithSignInError(msg)
    return pending


def _device_code(body: dict[str, Any]) -> _DeviceCode | None:
    """Read a pending sign-in out of LangSmith's answer.

    Returns:
        The pending sign-in, or `None` when the answer is missing a field or
            its approval page is not a web page.
    """
    secret = _text(body, "device_code")
    code = _text(body, "user_code")
    url = _text(body, "verification_uri_complete") or _text(body, "verification_uri")
    if not secret or not code or urlsplit(url).scheme not in {"http", "https"}:
        return None
    return _DeviceCode(
        secret=secret,
        code=code,
        url=url,
        lifetime=_seconds(body.get("expires_in"), _DEFAULT_CODE_LIFETIME),
        interval=_seconds(body.get("interval"), _DEFAULT_POLL_INTERVAL),
    )


async def _await_approval(
    http: httpx2.AsyncClient, endpoints: _Endpoints, pending: _DeviceCode
) -> dict[str, Any]:
    """Wait for the user to approve, then return LangSmith's token answer.

    Returns:
        The token answer. It holds secrets, so it must not be logged.

    Raises:
        LangSmithSignInError: If the user declines, the code expires, or
            LangSmith reports any other failure.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + pending.lifetime
    interval = pending.interval
    while loop.time() < deadline:
        await asyncio.sleep(interval)
        body = await _poll(http, endpoints, pending)
        if _text(body, "access_token"):
            return body
        error = _text(body, "error")
        if error == "slow_down":
            interval += _SLOW_DOWN_STEP
        elif error and error != "authorization_pending":
            raise LangSmithSignInError(_refusal(error))
    msg = "The sign-in code expired before it was approved. Try again."
    raise LangSmithSignInError(msg)


async def _poll(
    http: httpx2.AsyncClient, endpoints: _Endpoints, pending: _DeviceCode
) -> dict[str, Any]:
    """Ask LangSmith once whether the sign-in was approved.

    Returns:
        LangSmith's answer, or an empty mapping when the request failed in a
            way worth simply asking again after (a dropped connection, or an
            answer that is not JSON).
    """
    try:
        response = await http.post(
            endpoints.token,
            data={
                "grant_type": _DEVICE_GRANT,
                "client_id": _CLIENT_ID,
                "device_code": pending.secret,
                "resource": endpoints.issuer,
            },
        )
        body = response.json()
    except _httpx2().HTTPError, ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _refusal(error: str) -> str:
    """Return what to tell the user for an OAuth error code."""
    if error == "access_denied":
        return "The sign-in was declined."
    if error == "expired_token":
        return "The sign-in code expired before it was approved. Try again."
    return f"LangSmith refused the sign-in ({error})."


async def _revoke(profile: dict[str, Any]) -> None:
    """Ask LangSmith to revoke a profile's session, without insisting.

    A failure is logged and otherwise ignored: the caller forgets the session
    either way, and an unreachable LangSmith must not block signing out.
    """
    token = _refresh_token(profile)
    if not token:
        return
    http_mod = _httpx2()
    try:
        api_url = _checked_api_url(_text(profile, "api_url") or DEFAULT_API_URL)
        async with http_mod.AsyncClient(timeout=_TIMEOUT) as http:
            endpoints = await _discover(http, api_url)
            response = await http.post(endpoints.revoke, data={"token": token})
            response.raise_for_status()
    except (http_mod.HTTPError, LangSmithSignInError) as exc:
        # Only the exception type: an HTTP error's text can echo the request.
        logger.warning(
            "LangSmith did not confirm the sign-out (%s); forgot the session "
            "locally anyway",
            type(exc).__name__,
        )


def _open_browser(url: str) -> bool:
    """Launch a browser on `url`.

    Returns:
        Whether a browser launched.
    """
    try:
        return webbrowser.open(url)
    except webbrowser.Error, OSError:
        # `OSError` escapes when a configured launcher's binary is missing.
        logger.warning("Could not launch a browser for the LangSmith sign-in")
        return False


def _remember(api_url: str, issuer: str, token: dict[str, Any]) -> LangSmithSession:
    """Store a fresh session in the active profile.

    Other settings in the profile file are kept as they are.

    Returns:
        The session that was stored.
    """
    with _renewals_held_off():
        config = _read_profiles()
        name = _active_profile(config)
        profile = _profile(config, name)
        profile["api_url"] = api_url
        profile["oauth"] = _stored_tokens(issuer, token)
        workspace = _text(token, "workspace_id")
        if workspace:
            profile["workspace_id"] = workspace
        profiles = config.get("profiles")
        if not isinstance(profiles, dict):
            profiles = config["profiles"] = {}
        profiles[name] = profile
        config.setdefault("current_profile", name)
        _write_profiles(config)
    return LangSmithSession(
        profile=name,
        api_url=api_url,
        workspace_id=_text(profile, "workspace_id") or None,
    )


def _stored_tokens(issuer: str, token: dict[str, Any]) -> dict[str, str]:
    """Shape a token answer the way the LangSmith SDK and CLI store it.

    Returns:
        The `oauth` entry for a profile.
    """
    stored = {"access_token": _text(token, "access_token"), "issuer": issuer}
    refresh = _text(token, "refresh_token")
    if refresh:
        stored["refresh_token"] = refresh
    lifetime = _seconds(token.get("expires_in"), 0)
    if lifetime:
        expires = datetime.now(UTC) + timedelta(seconds=lifetime)
        stored["expires_at"] = expires.strftime("%Y-%m-%dT%H:%M:%SZ")
    return stored


def _forget(name: str) -> bool:
    """Drop the session from profile `name`, keeping its other settings.

    Returns:
        Whether there was a session to drop.
    """
    with _renewals_held_off():
        config = _read_profiles()
        profile = _profile(config, name)
        if profile.pop("oauth", None) is None:
            return False
        config["profiles"][name] = profile
        _write_profiles(config)
    return True


@contextlib.contextmanager
def _renewals_held_off() -> Iterator[None]:
    """Change the profile file while no LangSmith SDK is renewing a session in it.

    A renewal reads the file, asks LangSmith for new tokens, and writes the
    whole file back. A sign-in or sign-out saved in the middle of one would be
    undone by that write: a session just dropped would come back, renewed. The
    SDKs keep each other out with a lock beside the file, and this takes the
    same one.

    Raises:
        LangSmithSignInError: If another program holds the lock for too long.
    """
    try:
        from langsmith._internal._oauth_refresh_lock import (  # noqa: PLC2701 - the lock the SDKs share has no public name
            oauth_refresh_lock,
        )
    except ImportError:
        # An SDK that keeps its lock somewhere else. The change is still made.
        logger.debug("The LangSmith SDK's renewal lock was not found")
        yield
        return
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(
                oauth_refresh_lock(profile_path(), deadline=monotonic() + _LOCK_WAIT)
            )
        except OSError as exc:
            msg = (
                "Could not change the LangSmith profile file at "
                f"{profile_path()}: another program is using it. Try again."
            )
            raise LangSmithSignInError(msg) from exc
        yield


def _read_profiles() -> dict[str, Any]:
    """Load the profile file.

    Returns:
        Its contents, or an empty mapping when there is no file yet.

    Raises:
        LangSmithSignInError: If the file exists but cannot be read or is not
            a JSON object. It is never overwritten in that state.
    """
    path = profile_path()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        msg = f"Could not read the LangSmith profile file at {path}."
        raise LangSmithSignInError(msg) from exc
    if not isinstance(config, dict):
        msg = f"The LangSmith profile file at {path} is not in a known format."
        raise LangSmithSignInError(msg)
    return config


def _write_profiles(config: dict[str, Any]) -> None:
    """Replace the profile file, readable by its owner only.

    Raises:
        LangSmithSignInError: If the file cannot be written.
    """
    path = profile_path()
    temporary: str | None = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # `mkstemp` creates the file owner-only, so a token is never readable
        # by others, not even between the write and the rename.
        handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(json.dumps(config, indent=2) + "\n")
        Path(temporary).replace(path)
    except OSError as exc:
        if temporary is not None:
            with contextlib.suppress(OSError):
                Path(temporary).unlink()
        msg = f"Could not save the LangSmith profile file at {path}."
        raise LangSmithSignInError(msg) from exc


def _active_profile(config: dict[str, Any]) -> str:
    """Return the profile the LangSmith SDK would use for `config`."""
    chosen = os.environ.get("LANGSMITH_PROFILE", "").strip()
    return chosen or _text(config, "current_profile") or "default"


def _profile(config: dict[str, Any], name: str) -> dict[str, Any]:
    """Return profile `name` from `config`, or an empty one."""
    profiles = config.get("profiles")
    profile = profiles.get(name) if isinstance(profiles, dict) else None
    return profile if isinstance(profile, dict) else {}


def _oauth(profile: dict[str, Any]) -> dict[str, Any]:
    """Return a profile's stored session, or an empty mapping."""
    oauth = profile.get("oauth")
    return oauth if isinstance(oauth, dict) else {}


def _refresh_token(profile: dict[str, Any]) -> str:
    """Return a profile's refresh token, or an empty string."""
    return _text(_oauth(profile), "refresh_token")


def _text(mapping: dict[str, Any], key: str) -> str:
    """Return `mapping[key]` when it is a string, stripped, else empty."""
    value = mapping.get(key)
    return value.strip() if isinstance(value, str) else ""


def _seconds(value: object, default: int) -> int:
    """Return `value` as a positive whole number of seconds, else `default`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value) if value > 0 else default


__all__ = [
    "DEFAULT_API_URL",
    "LangSmithSession",
    "LangSmithSignInError",
    "SignInInteraction",
    "default_api_url",
    "find_session",
    "get_session",
    "profile_path",
    "same_langsmith",
    "sign_in",
    "sign_out",
]
