"""Tests for MCP configuration environment-variable expansion."""

from __future__ import annotations

import pytest

from deepagents_code.config import use_environment
from deepagents_code.mcp_config import preview_env_interpolation, resolve_mcp_server_env


class TestResolveMcpServerEnv:
    """Tests for supported `.mcp.json` interpolation fields."""

    def test_resolves_remote_url_and_headers(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`url` and header values resolve multiple references and defaults."""
        monkeypatch.setenv("MCP_HOST", "mcp.example.com")
        monkeypatch.setenv("MCP_TOKEN", "token")
        monkeypatch.delenv("MCP_SCHEME", raising=False)

        resolved = resolve_mcp_server_env(
            "remote",
            {
                "url": "${MCP_SCHEME:-https}://${MCP_HOST}/mcp",
                "headers": {
                    "Authorization": "Bearer ${MCP_TOKEN}",
                    "X-Origin": "${MCP_SCHEME:-https}-${MCP_HOST}",
                },
            },
        )

        assert resolved["url"] == "https://mcp.example.com/mcp"
        assert resolved["headers"] == {
            "Authorization": "Bearer token",
            "X-Origin": "https-mcp.example.com",
        }

    def test_resolved_value_containing_brace_is_not_rescanned(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A resolved value that itself contains `${` is emitted verbatim.

        The malformed-reference guard runs against the raw config string, so a
        substituted value that happens to contain `${...}` neither re-expands
        nor trips the malformed check.
        """
        monkeypatch.setenv("MCP_LITERAL", "keep-${NOT_A_REF}-literal")

        resolved = resolve_mcp_server_env("srv", {"command": "${MCP_LITERAL}"})

        assert resolved["command"] == "keep-${NOT_A_REF}-literal"

    def test_resolves_slack_app_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Custom credentials expand without mutating the source config."""
        monkeypatch.setenv("SLACK_CLIENT_ID", "custom-app")
        monkeypatch.setenv("SLACK_CLIENT_SECRET", "private-value")
        config = {
            "url": "https://mcp.slack.com/mcp",
            "auth": "oauth",
            "oauth": {
                "client_id": "${SLACK_CLIENT_ID}",
                "client_secret": "${SLACK_CLIENT_SECRET}",
            },
        }
        resolved = resolve_mcp_server_env("slack", config)
        assert resolved["oauth"] == {
            "client_id": "custom-app",
            "client_secret": "private-value",
        }
        assert config["oauth"]["client_secret"] == "${SLACK_CLIENT_SECRET}"

    @pytest.mark.parametrize(
        "oauth",
        [
            None,
            [],
            {},
            {"client_id": ""},
            {"client_id": 123},
            {"client_id": "app", "client_secret": ""},
            {"client_id": "app", "client_secret": "private\nvalue"},
            {"client_id": "app", "unknown": "private-value"},
            {"client_id": "app", "callback_url": "http://localhost:8765/callback"},
        ],
    )
    def test_rejects_invalid_slack_credentials(self, oauth: object) -> None:
        """Invalid settings fail without reflecting credential values."""
        with pytest.raises((TypeError, ValueError)) as error:
            resolve_mcp_server_env(
                "slack",
                {
                    "url": "https://mcp.slack.com/mcp",
                    "auth": "oauth",
                    "oauth": oauth,
                },
            )
        assert "private" not in str(error.value)

    @pytest.mark.parametrize(
        "callback_url",
        [
            "http://example.com:8765/callback",
            "http://localhost/callback",
            "http://localhost:0/callback",
            "http://localhost:65536/callback",
            "http://127.0.0.1:8765/other",
            "http://localhost:8765/callback?private=value",
        ],
    )
    def test_rejects_unsupported_callback(self, callback_url: str) -> None:
        with pytest.raises(ValueError, match="callback_url") as error:
            resolve_mcp_server_env(
                "server",
                {
                    "url": "https://example.com/mcp",
                    "auth": "oauth",
                    "oauth": {"client_id": "app", "callback_url": callback_url},
                },
            )
        assert callback_url not in str(error.value)

    def test_rejects_client_without_oauth_auth(self) -> None:
        """A client ID only applies to servers configured for OAuth."""
        with pytest.raises(ValueError, match="requires auth: oauth"):
            resolve_mcp_server_env(
                "server",
                {"url": "https://example.com/mcp", "oauth": {"client_id": "app"}},
            )

    def test_rejects_client_for_github(self) -> None:
        """GitHub signs in with its own device-flow app."""
        with pytest.raises(ValueError, match="not supported for GitHub"):
            resolve_mcp_server_env(
                "github",
                {
                    "url": "https://api.githubcopilot.com/mcp/",
                    "auth": "oauth",
                    "oauth": {"client_id": "app"},
                },
            )


class TestPreviewEnvInterpolation:
    """Display-only interpolation for the project MCP approval prompt."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("${CMD} serve", "/bin/docs serve"),
            ("${MISSING:-fallback}", "fallback"),
            ("${EMPTY}", ""),
            ("${MISSING}", "<unset MISSING>"),
            ("--auth ${API_TOKEN}", "--auth <API_TOKEN>"),
            (
                "https://${HOST}/mcp?key=${MY_API_KEY}",
                "https://h.test/mcp?key=<MY_API_KEY>",
            ),
            ("$CMD ${BAD", "$CMD ${BAD"),
        ],
    )
    def test_renders_effective_values(self, raw: str, expected: str) -> None:
        env = {
            "CMD": "/bin/docs",
            "EMPTY": "",
            "API_TOKEN": "hunter2",
            "MY_API_KEY": "hunter3",
            "HOST": "h.test",
        }
        with use_environment(env):
            assert preview_env_interpolation(raw) == expected
