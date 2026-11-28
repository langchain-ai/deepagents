"""Custom tools for the agent."""

from __future__ import annotations

import contextlib
import functools
import ipaddress
import logging
import socket
import threading
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import urljoin, urlparse

from langchain_core.tools import tool
from langgraph.config import get_config
from pydantic import Field

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from langchain_core.tools import BaseTool
    from tavily import TavilyClient

logger = logging.getLogger(__name__)

_UNSET = object()
_tavily_client: TavilyClient | object | None = _UNSET

_WEB_SEARCH_MARKER = "deepagents_web_search"
"""Tool-metadata key marking a workspace-bound `web_search` variant.

Read by `is_web_search_tool`, the same way MCP read-only hints are read off
tool metadata, so a variant does not have to be registered anywhere.
"""

_WEB_SEARCH_TOKEN = object()
"""Value `is_web_search_tool` requires under `_WEB_SEARCH_MARKER`.

A module-private object rather than `True` so the marker cannot be forged: MCP
tool metadata is deserialized JSON, which can carry the key but never this
identity. Callers therefore need no separate "is this tool remote?" guard.
"""

_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_MAX_FETCH_REDIRECTS = 5

# Maintainer note: `deepagents-talon` imports `web_search` and `fetch_url`
# directly from this module. Keep their names, signatures, and return/error dict
# shapes stable unless `deepagents-talon` is migrated in the same change.

# Module-level lock guarding the urllib3 connection-factory monkeypatch used by
# `_pinned_dns`. The patch is process-global, so serializing fetches keeps
# concurrent calls from clobbering each other's pinned IP set.
_dns_pin_lock = threading.Lock()


class _UrlValidationError(ValueError):
    """Raised by `_validate_url` for scheme/DNS/SSRF-blocked URLs.

    Distinguishes intentional SSRF-guard rejections from incidental
    `ValueError`s raised elsewhere in the fetch path (e.g., markdown
    conversion).
    """


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if `ip` belongs to a non-publicly-routable range.

    Rejects: private (RFC1918/ULA), loopback, link-local (including cloud
    IMDS at `169.254.169.254`), reserved, multicast, unspecified
    (`0.0.0.0`/`::`), and anything `ipaddress` does not consider globally
    routable (catches benchmarking, documentation, and similar ranges the
    explicit predicates miss).

    IPv4-mapped IPv6 (`::ffff:a.b.c.d`) and 6to4 (`2002::/16`) are unwrapped
    to their underlying IPv4 address before the checks so that private
    space tunneled inside an IPv6 wrapper is still caught — e.g.,
    `::ffff:127.0.0.1` and `2002:a9fe:a9fe::1` (6to4 over IMDS) both
    evaluate as blocked.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _encode_hostname(hostname: str) -> str:
    """Encode `hostname` exactly the way `requests` will before dialing it.

    `requests.PreparedRequest.prepare_url` leaves ASCII hosts untouched and
    passes non-ASCII hosts through `idna.encode(host, uts46=True)` (IDNA
    2008 / UTS-46). The stdlib `"idna"` codec implements IDNA 2003, which
    maps some labels differently (e.g. `faß` -> `fass` vs `xn--fa-hia`).
    The SSRF guard must resolve and pin the same name the socket dials, so
    both `_validate_url` and `_pinned_dns` use this encoder.

    Args:
        hostname: Hostname as parsed from the URL.

    Returns:
        The ASCII hostname `requests` will connect to.

    Raises:
        _UrlValidationError: If the hostname cannot be IDNA-encoded.
    """
    if hostname.isascii():
        return hostname

    import idna

    try:
        return idna.encode(hostname, uts46=True).decode("ascii")
    except (idna.IDNAError, UnicodeError) as exc:
        msg = f"Could not encode hostname {hostname!r} as IDNA: {exc}"
        raise _UrlValidationError(msg) from exc


def _validate_url(url: str) -> list[str]:
    """Reject URLs that target private/internal/metadata addresses.

    Resolves the URL's hostname and rejects any URL whose hostname resolves
    to a private, loopback, link-local (includes cloud IMDS at
    `169.254.169.254`), reserved, multicast, or unspecified IP — including
    such addresses wrapped in IPv4-mapped IPv6 (`::ffff:...`) or 6to4
    (`2002::/16`). This is the SSRF guard required because the URL is
    supplied by an LLM agent and may originate from prompt-injected content.

    Note:
        This function resolves DNS once. The HTTP client must be pinned to
        the returned IP list (see `_pinned_dns`) to close the TOCTOU window
        against attacker-controlled DNS (rebinding).

    Args:
        url: Candidate URL to validate.

    Returns:
        The list of validated IP strings the hostname resolves to.

            Callers should pin the outgoing connection to one of these IPs.

    Raises:
        _UrlValidationError: If the URL is malformed, uses a disallowed
            scheme, has an ambiguous host, fails DNS resolution, or
            resolves to a blocked address.
    """  # noqa: DOC502  # raised by the helpers this delegates to
    _, hostname = _canonical_target(url)
    return _resolve_validated_ips(hostname, url)


def _canonical_target(url: str) -> tuple[str, str]:
    r"""Return `url` exactly as `requests` will send it, plus its hostname.

    The SSRF guard must vet the host the transport actually connects to.
    `urllib.parse` and urllib3 disagree on some inputs — e.g. for
    `http://127.0.0.1\@example.com/`, `urlparse` reports `example.com`
    while urllib3 treats the backslash as a path separator and connects to
    `127.0.0.1`. Canonicalizing through `requests` first, then requiring
    both parsers to agree on the canonical form, closes that whole class.

    Args:
        url: Candidate URL.

    Returns:
        The canonical URL (a fixed point of `requests` preparation, so
            `session.get` sends it unchanged) and its lowercase,
            IDNA-encoded hostname.

    Raises:
        _UrlValidationError: If the URL uses a disallowed scheme, lacks a
            hostname, contains a backslash, or parses ambiguously.
    """
    _check_scheme_and_host(url)
    if "\\" in url:
        msg = "URL contains a backslash, which HTTP clients parse inconsistently"
        raise _UrlValidationError(msg)

    canonical = _prepare_url(url)
    if _prepare_url(canonical) != canonical:
        msg = f"URL {url!r} does not have a stable canonical form"
        raise _UrlValidationError(msg)

    from urllib3.util import parse_url

    hostname = urlparse(canonical).hostname
    transport_host = (parse_url(canonical).host or "").strip("[]").lower()
    if not hostname or hostname != transport_host:
        msg = f"URL {url!r} has an ambiguous host ({hostname!r} vs {transport_host!r})"
        raise _UrlValidationError(msg)
    return canonical, hostname


def _check_scheme_and_host(url: str) -> None:
    """Reject non-http(s) schemes and host-less URLs with specific messages.

    Raises:
        _UrlValidationError: If the scheme is disallowed or the host missing.
    """
    parsed = urlparse(url)
    if parsed.scheme not in _ALLOWED_URL_SCHEMES:
        msg = f"URL scheme not allowed: {parsed.scheme!r} (must be http or https)"
        raise _UrlValidationError(msg)
    if not parsed.hostname:
        msg = "URL is missing a hostname"
        raise _UrlValidationError(msg)


def _prepare_url(url: str) -> str:
    """Normalize `url` the way `requests` does before sending it.

    Returns:
        The prepared URL string.

    Raises:
        _UrlValidationError: If `requests` rejects the URL as malformed.
    """
    import requests

    try:
        prepared = requests.Request("GET", url).prepare().url
    except (requests.exceptions.RequestException, ValueError, UnicodeError) as exc:
        msg = f"Malformed URL {url!r}: {exc}"
        raise _UrlValidationError(msg) from exc
    if not prepared:
        msg = f"Malformed URL {url!r}"
        raise _UrlValidationError(msg)
    return prepared


def _resolve_validated_ips(hostname: str, url: str) -> list[str]:
    """Resolve `hostname` and return its IPs, rejecting any blocked address.

    Args:
        hostname: Canonical hostname from `_canonical_target`.
        url: Original URL, used only in log and error messages.

    Returns:
        Every IP `hostname` resolves to, all confirmed non-blocked.

    Raises:
        _UrlValidationError: If the hostname cannot be IDNA-encoded or
            resolved, or resolves to a blocked address.
    """
    encoded_hostname = _encode_hostname(hostname)

    try:
        infos = socket.getaddrinfo(
            encoded_hostname,
            None,
            type=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
        )
    except socket.gaierror as exc:
        msg = f"Could not resolve hostname {hostname!r}: {exc}"
        raise _UrlValidationError(msg) from exc

    validated_ips: list[str] = []
    for info in infos:
        # `sockaddr[0]` may include an IPv6 scope id (`fe80::1%eth0`); strip
        # it before parsing so `ipaddress.ip_address` never raises.
        raw_ip = str(info[4][0]).split("%", 1)[0]
        ip = ipaddress.ip_address(raw_ip)
        if _is_blocked_ip(ip):
            logger.warning(
                "SSRF guard blocked URL %r: hostname %r resolves to %s",
                url,
                hostname,
                ip,
            )
            msg = (
                f"URL hostname {hostname!r} resolves to blocked address {ip} "
                "(private, loopback, link-local, reserved, or non-global range)"
            )
            raise _UrlValidationError(msg)
        validated_ips.append(raw_ip)

    if not validated_ips:
        msg = f"Hostname {hostname!r} resolved to no addresses"
        raise _UrlValidationError(msg)

    return validated_ips


class _UnpinnedHostError(OSError):
    """Raised when a fetch tries to dial a host other than the pinned one.

    An `OSError` so urllib3 wraps it as a connection failure and `requests`
    surfaces it as `ConnectionError`, which `fetch_url` already reports.
    """


@contextlib.contextmanager
def _pinned_dns(hostname: str, allowed_ips: list[str]) -> Iterator[None]:
    """Force outgoing urllib3 connections for `hostname` to use `allowed_ips`.

    Patches `urllib3.util.connection.create_connection` for the duration of
    the context so that `requests` cannot re-resolve `hostname` to a
    different IP than the one `_validate_url` vetted (defends against DNS
    rebinding TOCTOU). The patch is process-global, so the module lock
    serializes concurrent fetches.

    The pin fails closed for the thread that entered the context: any other
    host it dials is refused rather than resolved normally, so a mismatch
    between the validated and dialed hostname can never bypass the guard.
    urllib3 connects synchronously on the calling thread, so connections
    made by unrelated threads while the patch is installed pass through
    unchanged.

    Args:
        hostname: The exact hostname (already encoded by the caller via
            `_encode_hostname`) whose resolution must be pinned.
        allowed_ips: The IPs `_validate_url` confirmed are safe to connect
            to. Tried in order; the first that accepts the connection wins.
    """
    from urllib3.util import connection as urllib3_connection

    with _dns_pin_lock:
        original = urllib3_connection.create_connection
        pinned_thread = threading.get_ident()

        def patched(
            address: tuple[str, int], *args: Any, **kwargs: Any
        ) -> socket.socket:
            host, port = address[0], address[1]
            if host != hostname:
                if threading.get_ident() == pinned_thread:
                    msg = (
                        f"Refusing to connect to {host!r}: only the validated "
                        f"host {hostname!r} may be dialed during this fetch"
                    )
                    raise _UnpinnedHostError(msg)
                return original(address, *args, **kwargs)
            last_exc: OSError | None = None
            for ip in allowed_ips:
                try:
                    return original((ip, port), *args, **kwargs)
                except OSError as exc:
                    last_exc = exc
            assert last_exc is not None  # noqa: S101  # loop body guarantees this
            raise last_exc

        urllib3_connection.create_connection = patched  # ty: ignore[invalid-assignment]  # signature matches at runtime
        try:
            yield
        finally:
            urllib3_connection.create_connection = original


class _TextExtractor(HTMLParser):
    """Extract text content from HTML as a markdownify fallback.

    The character data inside raw-text elements (`script`, `style`,
    `noscript`, `template`) is skipped so the fallback never emits
    JavaScript or CSS source from the fetched (untrusted) page as page
    content.
    """

    # Tags whose character data is never page content. Suppressed via an
    # explicit allowlist of skipped tags rather than trying to detect script
    # payloads after the fact.
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],  # noqa: ARG002  # required by HTMLParser override
    ) -> None:
        """Enter a raw-text element so its data is skipped."""
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        """Leave a raw-text element."""
        if tag in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        """Collect non-empty, whitespace-collapsed text outside skipped tags."""
        if self._skip_depth:
            return
        text = " ".join(data.split())
        if text:
            self.parts.append(text)

    def get_text(self) -> str:
        """Return extracted text fragments separated by blank lines."""
        return "\n\n".join(self.parts)


def _html_to_markdown_content(html: str, markdownify: Callable[[str], str]) -> str:
    """Convert HTML to markdown, falling back to plain text on recursion.

    Args:
        html: Raw HTML to convert.
        markdownify: The `markdownify.markdownify` callable, injected so this
            module avoids an eager top-level import of the optional dependency.

    Returns:
        Markdown content, or text extracted from the HTML if markdown
        conversion exceeds the recursion limit. Returns an empty string if
        the text-extraction fallback itself fails.
    """
    try:
        return markdownify(html)
    except RecursionError:
        logger.warning(
            "markdownify hit recursion depth; falling back to text extraction",
            exc_info=True,
        )

    # Best-effort plain-text extraction. Guard it so a failure here (e.g. the
    # same pathological input that exhausted markdownify's recursion) cannot
    # re-introduce the uncaught crash this fallback exists to prevent.
    try:
        parser = _TextExtractor()
        parser.feed(html)
        parser.close()
    except Exception:  # fallback is best-effort; must never propagate
        logger.warning("text-extraction fallback failed", exc_info=True)
        return ""
    return parser.get_text()


def _missing_tavily_key_error(query: object) -> dict[str, object]:
    """Return the payload the model sees when no Tavily key is configured.

    Shared by the built-in and workspace-bound variants: `is_web_search_tool`
    treats them as one tool, so they have to fail identically.

    Returns:
        Error payload naming the env var to set.
    """
    return {
        "error": "Tavily API key not configured. "
        "Please set TAVILY_API_KEY environment variable.",
        "query": query,
    }


def _missing_package_error(exc: ImportError) -> dict[str, str]:
    """Return the payload the model sees when an optional package is absent.

    Returns:
        Error payload naming the missing package.
    """
    return {"error": f"Required package not installed: {exc.name}."}


def _get_tavily_client() -> TavilyClient | None:
    """Get or initialize the lazy Tavily client singleton.

    Returns:
        TavilyClient instance, or None if API key is not configured.
    """
    global _tavily_client  # noqa: PLW0603  # Module-level cache requires global statement
    if _tavily_client is not _UNSET:
        return _tavily_client  # ty: ignore[invalid-return-type]  # narrowed by sentinel check

    from deepagents_code.config import credentials

    if credentials.has_tavily:
        from tavily import TavilyClient as _TavilyClient

        _tavily_client = _TavilyClient(api_key=credentials.tavily_api_key)
    else:
        _tavily_client = None
    return _tavily_client


def create_web_search_tool(api_key: str) -> BaseTool:
    """Bind web search to one workspace credential.

    The schema is taken from `web_search` via `functools.wraps` so the built-in
    and workspace-bound variants can never present different arguments. The two
    also have to fail the same way: `is_web_search_tool` treats them as one, so
    a missing package or an unusable key must return the payload the model can
    act on rather than raising.

    Returns:
        Workspace-bound web search tool.
    """
    # Built on first use and reused: a per-call client would open a fresh
    # connection pool and repeat the TLS handshake for every search.
    client: TavilyClient | None = None

    @tool("web_search")
    @functools.wraps(web_search)
    def workspace_web_search(**kwargs: Any) -> object:
        nonlocal client
        if not api_key:
            return _missing_tavily_key_error(kwargs.get("query"))
        if client is None:
            try:
                from tavily import TavilyClient as _TavilyClient

                client = _TavilyClient(api_key=api_key)
            except ImportError as exc:
                return _missing_package_error(exc)
        return _search_with_tavily(client, **kwargs)

    workspace_web_search.metadata = {
        **(workspace_web_search.metadata or {}),
        _WEB_SEARCH_MARKER: _WEB_SEARCH_TOKEN,
    }
    return workspace_web_search


def is_web_search_tool(candidate: object) -> bool:
    """Return whether `candidate` is a built-in or workspace-bound search tool.

    Returns:
        `True` for the module-level tool or any variant the factory marked.
    """
    if candidate is web_search:
        return True
    metadata = getattr(candidate, "metadata", None) or {}
    return metadata.get(_WEB_SEARCH_MARKER) is _WEB_SEARCH_TOKEN


@tool
def get_current_thread_id() -> str:
    """Get the current Deep Agents thread ID for LangSmith or MCP tooling.

    Returns:
        The current `configurable.thread_id`, or an explanatory message if missing.
    """
    thread_id = get_config().get("configurable", {}).get("thread_id")
    if isinstance(thread_id, str) and thread_id:
        return thread_id
    return "No current thread ID is available."


def web_search(  # noqa: ANN201  # Return type depends on dynamic tool configuration
    query: Annotated[
        str,
        Field(description="The search query (be specific and detailed)."),
    ],
    max_results: Annotated[
        int,
        Field(description="Number of results to return."),
    ] = 5,
    topic: Annotated[
        Literal["general", "news", "finance"],
        Field(
            description=(
                'Search topic type: "general" for most queries, "news" for '
                'current events, or "finance".'
            )
        ),
    ] = "general",
    include_raw_content: Annotated[
        bool,
        Field(
            description=(
                "Include full page content (uses more tokens). Prefer `fetch_url` "
                "for a single URL."
            )
        ),
    ] = False,
):
    """Search the web for current information.

    Returns:
        Search hits with title, URL, snippet, and score.
    """
    client = _get_tavily_client()
    if client is None:
        return _missing_tavily_key_error(query)
    return _search_with_tavily(
        client,
        query=query,
        max_results=max_results,
        topic=topic,
        include_raw_content=include_raw_content,
    )


def _search_with_tavily(
    client: TavilyClient,
    *,
    query: str,
    max_results: int,
    topic: Literal["general", "news", "finance"],
    include_raw_content: bool,
) -> object:
    """Execute a Tavily search with the standard error translation.

    Returns:
        Search hits or a translated error payload.
    """
    try:
        import requests
        from tavily import (
            BadRequestError,
            InvalidAPIKeyError,
            MissingAPIKeyError,
            UsageLimitExceededError,
        )
        from tavily.errors import ForbiddenError, TimeoutError as TavilyTimeoutError
    except ImportError as exc:
        return _missing_package_error(exc)

    try:
        return client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
    except (
        requests.exceptions.RequestException,
        ValueError,
        TypeError,
        # Tavily-specific exceptions
        BadRequestError,
        ForbiddenError,
        InvalidAPIKeyError,
        MissingAPIKeyError,
        TavilyTimeoutError,
        UsageLimitExceededError,
    ) as e:
        return {"error": f"Web search error: {e!s}", "query": query}


def fetch_url(
    url: Annotated[
        str,
        Field(description="The URL to fetch (must be a valid HTTP/HTTPS URL)."),
    ],
    timeout: Annotated[
        int,
        Field(description="Request timeout in seconds."),
    ] = 30,
) -> dict[str, Any]:
    """Fetch a URL and return the page content as markdown.

    Returns:
        Fetched page markdown plus status metadata.
    """
    try:
        import requests
        from markdownify import markdownify
    except ImportError as exc:
        return _missing_package_error(exc)

    try:
        response = _fetch_with_redirects(url, timeout=timeout)
    except _UrlValidationError as e:
        return {
            "error": f"Fetch URL error: {e!s}",
            "url": url,
            "category": "validation",
        }
    except requests.exceptions.TooManyRedirects as e:
        return {"error": f"Fetch URL error: {e!s}", "url": url, "category": "redirects"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Fetch URL error: {e!s}", "url": url, "category": "network"}

    markdown_content = _html_to_markdown_content(response.text, markdownify)
    if not markdown_content:
        logger.warning(
            "fetch_url produced empty content for %s (status %s)",
            response.url,
            response.status_code,
        )
    return {
        "url": str(response.url),
        "markdown_content": markdown_content,
        "status_code": response.status_code,
        "content_length": len(markdown_content),
    }


def _fetch_with_redirects(url: str, *, timeout: int) -> Any:  # noqa: ANN401  # requests.Response, but kept dynamic to avoid eager import
    """Fetch `url`, re-validating each redirect hop against the SSRF guard.

    Each hop is validated by `_validate_url` and its connection pinned to
    the validated IP via `_pinned_dns`. Caps at `_MAX_FETCH_REDIRECTS`
    redirects (so up to `_MAX_FETCH_REDIRECTS + 1` total hops counting the
    initial request). Network/HTTP errors propagate as
    `requests.exceptions.RequestException` (or its subclasses).

    Args:
        url: Initial URL to fetch.
        timeout: Per-request timeout in seconds.

    Returns:
        The final `requests.Response` for the non-redirect terminal hop.

    Raises:
        _UrlValidationError: If any hop fails SSRF validation or returns a
            3xx without a `Location` header.
        requests.exceptions.TooManyRedirects: If the redirect cap is exceeded.
    """
    import requests

    current_url = url
    session = requests.Session()
    # DNS pinning only protects the direct target connection. Environment
    # proxies resolve the target separately, so they must be disabled here.
    session.trust_env = False
    for _hop in range(_MAX_FETCH_REDIRECTS + 1):
        # Validate, pin, and send the *canonical* URL so the host the guard
        # vetted is the host urllib3 connects to (see `_canonical_target`).
        target, hostname = _canonical_target(current_url)
        validated_ips = _resolve_validated_ips(hostname, current_url)
        encoded_hostname = _encode_hostname(hostname)

        with _pinned_dns(encoded_hostname, validated_ips):
            response = session.get(
                target,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0 (compatible; DeepAgents/1.0)"},
                allow_redirects=False,
            )

        # 300-399 covers every redirect class. `requests.Response.is_redirect`
        # also checks for a `Location` header, which would hide malformed 3xx
        # responses — so we check the raw status code instead.
        if 300 <= response.status_code < 400:  # noqa: PLR2004  # HTTP redirect class
            location = response.headers.get("Location")
            if not location:
                msg = (
                    f"Redirect response (status {response.status_code}) at "
                    f"{current_url!r} is missing a Location header"
                )
                raise _UrlValidationError(msg)
            current_url = urljoin(target, location)
            continue

        response.raise_for_status()
        return response

    msg = f"Exceeded {_MAX_FETCH_REDIRECTS} redirects starting from {url!r}"
    raise requests.exceptions.TooManyRedirects(msg)
