"""Ordered provider registry for MCP OAuth dispatch.

`resolve_provider` walks `_REGISTRY` in order and returns the first
provider whose `matches(url)` is `True`. `GenericProvider` sits last so
spec-compliant servers always resolve to a usable policy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

from deepagents_code.mcp_providers.base import GenericProvider, OAuthProvider
from deepagents_code.mcp_providers.github import GitHubProvider
from deepagents_code.mcp_providers.slack import SlackProvider

_REGISTRY: tuple[OAuthProvider, ...] = (
    SlackProvider(),
    GitHubProvider(),
    GenericProvider(),
)
"""Ordered provider list; `GenericProvider` must stay last as the fallback."""


def resolve_provider(
    server_url: str, *, oauth: Mapping[str, str] | None = None
) -> OAuthProvider:
    """Return the provider policy that owns `server_url`.

    Args:
        server_url: Remote MCP endpoint URL.
        oauth: Validated OAuth client settings from the server configuration.

    Returns:
        The first matching `OAuthProvider`; falls back to `GenericProvider`.

    Raises:
        RuntimeError: If no provider matches (unreachable in practice since
            `GenericProvider.matches` always returns `True`).
    """
    for provider in _REGISTRY:
        if provider.matches(server_url):
            if not oauth:
                return provider
            if isinstance(provider, SlackProvider):
                return SlackProvider(
                    client_id=oauth["client_id"],
                    client_secret=oauth.get("client_secret"),
                )
            if isinstance(provider, GenericProvider):
                return GenericProvider(
                    client_id=oauth["client_id"],
                    client_secret=oauth.get("client_secret"),
                )
            return provider
    msg = f"No MCP OAuth provider matched {server_url!r}"
    raise RuntimeError(msg)
