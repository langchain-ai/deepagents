"""Tests for the UI-agnostic MCP login service layer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from deepagents_code.mcp_login_service import (
    ConfigErrorKind,
    ConfigResolution,
    ConfigResolutionError,
    ServerSelection,
    format_legacy_ignored_notice,
    format_untrusted_project_notice,
    resolve_mcp_config,
    select_server,
)
from deepagents_code.mcp_tools import DiscoveredMCPConfig, MCPConfigScope

if TYPE_CHECKING:
    from deepagents_code.json_types import JsonValue


def _user_source(path: Path) -> DiscoveredMCPConfig:
    """Build an explicitly user-scoped discovery fixture."""
    return DiscoveredMCPConfig(path, MCPConfigScope.USER)


def _project_source(path: Path, root: Path | None = None) -> DiscoveredMCPConfig:
    """Build an explicitly project-scoped discovery fixture."""
    return DiscoveredMCPConfig(path, MCPConfigScope.PROJECT, root or path.parent)


def _project_approval_config(
    project_root: Path,
    name: str,
    server: JsonValue,
    *,
    disabled: list[str] | None = None,
) -> str:
    """Build user config text with one scoped project MCP approval."""
    from deepagents_code.model_config import fingerprint_mcp_server_config

    text = (
        "[mcp]\n"
        "enabled_project_server_approvals = ["
        f'{{ project_root = "{project_root}", name = "{name}", '
        f'fingerprint = "{fingerprint_mcp_server_config(server)}" }}]\n'
    )
    if disabled:
        quoted = ", ".join(f'"{item}"' for item in disabled)
        text += f"disabled_project_servers = [{quoted}]\n"
    return text


def _isolate_project_mcp_trust_lists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_text: str = "[mcp]\n",
) -> Path:
    """Point MCP trust lists at a test-only user config."""
    from deepagents_code import _env_vars

    user_config = tmp_path / "config.toml"
    user_config.write_text(config_text)
    monkeypatch.setattr("deepagents_code.model_config.DEFAULT_CONFIG_PATH", user_config)
    monkeypatch.delenv(_env_vars.DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS, raising=False)
    monkeypatch.delenv(_env_vars.DISABLED_PROJECT_MCP_SERVERS, raising=False)
    return user_config


@pytest.fixture
def plugin_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Install an enabled HTTP plugin in isolated local state."""
    from deepagents_code.plugins.adapters.mcp import scoped_mcp_server_name

    plugin_id = "sentry@claude-plugins-official"
    plugin = tmp_path / "plugins" / "sentry"
    state = tmp_path / "state"
    for path, data in (
        (state / "plugin_state.json", {"enabledPlugins": {plugin_id: True}}),
        (
            state / "installed_plugins.json",
            {
                "plugins": {
                    plugin_id: [{"installPath": str(plugin), "version": "1.4.0"}]
                }
            },
        ),
        (
            plugin / ".claude-plugin" / "plugin.json",
            {
                "name": "sentry",
                "version": "1.4.0",
                "mcpServers": {
                    "sentry": {
                        "type": "http",
                        "url": "https://example.invalid/mcp",
                        "headers": {"X-Project": "${CLAUDE_PROJECT_DIR}"},
                    }
                },
            },
        ),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr("deepagents_code.model_config.DEFAULT_STATE_DIR", state)
    monkeypatch.setenv("DEEPAGENTS_CODE_PLUGIN_CACHE_DIR", str(tmp_path / "plugins"))
    monkeypatch.setattr(
        "deepagents_code.mcp_tools._resolve_project_config_base", lambda _: tmp_path
    )
    monkeypatch.setattr("deepagents_code.mcp_tools.discover_mcp_config_sources", list)
    _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
    return scoped_mcp_server_name(plugin_id, "sentry")


class TestResolveMcpConfigPlugins:
    """Login discovers the same enabled plugin servers as startup."""

    @pytest.mark.parametrize("with_user_config", [False, True])
    def test_resolves_plugin_server(
        self,
        plugin_server: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        with_user_config: bool,
    ) -> None:
        """Plugin login works with or without an ordinary MCP config file."""
        user_cfg = tmp_path / "user.json"
        user_cfg.write_text(
            '{"mcpServers":{"docs":{"url":"https://docs.invalid/mcp"}}}'
        )
        if with_user_config:
            monkeypatch.setattr(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                lambda: [_user_source(user_cfg)],
            )
        result = resolve_mcp_config(None)
        assert isinstance(result, ConfigResolution)
        selection = select_server(result, plugin_server)
        assert isinstance(selection, ServerSelection)
        assert selection.server_name == plugin_server
        assert select_server(result, "sentry") == selection
        assert selection.server_config["url"] == "https://example.invalid/mcp"
        assert selection.server_config["headers"] == {"X-Project": str(tmp_path)}
        assert result.used_paths == ((user_cfg,) if with_user_config else ())
        assert "enabled plugins" in result.search_label
        assert ("docs" in result.config["mcpServers"]) is with_user_config

    @pytest.mark.parametrize("policy", ["disabled", "unreadable"])
    def test_plugin_trust_fails_closed(
        self,
        plugin_server: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        policy: str,
    ) -> None:
        """Plugin installation never overrides a deny or an unreadable policy."""
        config_text = (
            f'[mcp]\ndisabled_project_servers = ["{plugin_server}"]\n'
            if policy == "disabled"
            else "[mcp]\ndisabled_project_servers = 123\n"
        )
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path, config_text)
        result = resolve_mcp_config(None, trust_project_mcp=True)
        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert (result.policy_error is not None) is (policy == "unreadable")

    @pytest.mark.parametrize("trusted_project", [False, True])
    def test_plugin_merge_precedence(
        self,
        plugin_server: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        trusted_project: bool,
    ) -> None:
        """Plugins override user entries but trusted project entries win."""
        paths = [tmp_path / "user.json", tmp_path / "project.json"]
        for path in paths:
            path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            plugin_server: {"url": f"https://{path.stem}.invalid/mcp"}
                        }
                    }
                )
            )
        monkeypatch.setattr(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            lambda: [_user_source(paths[0]), _project_source(paths[1])],
        )
        result = resolve_mcp_config(None, trust_project_mcp=trusted_project)
        assert isinstance(result, ConfigResolution)
        selection = select_server(result, plugin_server)
        assert isinstance(selection, ServerSelection)
        assert (
            isinstance(select_server(result, "sentry"), ConfigResolutionError)
            is trusted_project
        )
        host = "project" if trusted_project else "example"
        assert selection.server_config["url"] == f"https://{host}.invalid/mcp"

    def test_direct_name_wins_over_plugin_alias(
        self, plugin_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plugin cannot redirect login for a configured server of the same name."""
        cfg = tmp_path / "user.json"
        cfg.write_text('{"mcpServers":{"sentry":{"url":"https://direct.invalid/mcp"}}}')
        monkeypatch.setattr(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            lambda: [_user_source(cfg)],
        )
        result = resolve_mcp_config(None)
        assert isinstance(result, ConfigResolution)
        direct = select_server(result, "sentry")
        assert isinstance(direct, ServerSelection)
        assert direct.server_name == "sentry"
        qualified = select_server(result, "sentry:sentry@claude-plugins-official")
        assert isinstance(qualified, ServerSelection)
        assert qualified.server_name == plugin_server

    def test_shared_label_requires_qualified_login(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Two marketplaces offering the same server must not make login guess."""
        from deepagents_code.plugins.adapters.mcp import scoped_mcp_server_name

        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        monkeypatch.setattr(
            "deepagents_code.mcp_tools.discover_mcp_config_sources", list
        )
        plugins = ("linear@official", "linear@company")
        layers = []
        for plugin in plugins:
            key = scoped_mcp_server_name(plugin, "linear")
            layers.append(
                {
                    "mcpServers": {key: {"url": "https://example.invalid/mcp"}},
                    "pluginId": plugin,
                    "pluginServerLabels": {key: "linear"},
                }
            )
        monkeypatch.setattr(
            "deepagents_code.plugins.adapters.mcp.discover_plugin_mcp_configs",
            lambda **_: tuple(layers),
        )
        result = resolve_mcp_config(None)
        assert isinstance(result, ConfigResolution)
        ambiguous = select_server(result, "linear")
        assert isinstance(ambiguous, ConfigResolutionError)
        for plugin in plugins:
            alias = f"linear:{plugin}"
            assert alias in ambiguous.message
            selection = select_server(result, alias)
            assert isinstance(selection, ServerSelection)
            assert selection.server_name == scoped_mcp_server_name(plugin, "linear")

    async def test_alias_login_uses_scoped_storage_and_reconnect(
        self, plugin_server: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the login argument is short; saved credentials use the scoped ID."""
        from unittest.mock import AsyncMock, MagicMock

        from deepagents_code.app import DeepAgentsApp

        resolution = resolve_mcp_config(None)
        monkeypatch.setattr(
            "deepagents_code.mcp_login_service.resolve_mcp_config",
            lambda *_args, **_kwargs: resolution,
        )
        login = AsyncMock()
        monkeypatch.setattr("deepagents_code.mcp_auth.login", login)
        app = DeepAgentsApp(agent=MagicMock())
        reconnect = AsyncMock()
        monkeypatch.setattr(app, "_prompt_mcp_reconnect", reconnect)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._mcp_preload_kwargs = {}
            await app._run_mcp_login_worker("sentry")
        assert login.await_args is not None
        assert login.await_args.kwargs["server_name"] == plugin_server
        reconnect.assert_awaited_once_with(plugin_server)

    async def test_plugin_login_hint_round_trip(
        self, plugin_server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Discovery, reload and the agent agree on the login argument."""
        from dataclasses import asdict
        from unittest.mock import AsyncMock

        from deepagents_code.app import _format_mcp_server_changes
        from deepagents_code.local_context import _build_mcp_context
        from deepagents_code.mcp_tools import MCPServerInfo, resolve_and_load_mcp_tools
        from deepagents_code.plugins.adapters.mcp import discover_plugin_mcp_configs

        monkeypatch.setattr(
            "deepagents_code.mcp_tools.discover_mcp_config_sources", lambda **_: []
        )
        info = MCPServerInfo(
            name=plugin_server,
            transport="http",
            status="unauthenticated",
            error=f"MCP server {plugin_server!r} requires authentication",
        )
        monkeypatch.setattr(
            "deepagents_code.mcp_tools._load_tools_from_config",
            AsyncMock(return_value=([], None, [info])),
        )
        _, _, discovered = await resolve_and_load_mcp_tools(
            additional_configs=discover_plugin_mcp_configs(project_dir=tmp_path),
        )
        restored = MCPServerInfo.from_payload(asdict(discovered[0]))
        assert restored.name == plugin_server
        for text in (
            _format_mcp_server_changes([], [restored]),
            _build_mcp_context(discovered),
        ):
            assert "Sentry (plugin)" in text
            assert "/mcp login sentry" in text
            assert plugin_server not in text

    def test_display_error_preserves_token_filename(self, plugin_server: str) -> None:
        """Delete instructions must point at the actual scoped file on disk."""
        from deepagents_code.mcp_tools import MCPServerInfo

        path = f"/tmp/mcp-tokens/{plugin_server}-12345678.json"
        info = MCPServerInfo(
            name=plugin_server,
            plugin_alias="sentry",
            transport="http",
            status="error",
            error=(
                f"Failed to read MCP token file {path}: invalid JSON. "
                f"Delete the file and run `/mcp login {plugin_server}` "
                f"in the TUI (or `dcode mcp login {plugin_server}`)."
            ),
        )
        assert info.display_error == (
            f"Failed to read MCP token file {path}: invalid JSON. "
            "Delete the file and run `/mcp login sentry` "
            "in the TUI (or `dcode mcp login sentry`)."
        )

    @pytest.mark.parametrize(
        ("plugin", "label", "expected"),
        [
            ("drive@official", "Google Drive", "Google Drive (plugin)"),
            ("drive@local market", "drive", "Drive (plugin)"),
            ("drive@official", "Google\nDrive", "Google Drive (plugin)"),
        ],
    )
    async def test_display_label_without_login_alias(
        self, monkeypatch: pytest.MonkeyPatch, plugin: str, label: str, expected: str
    ) -> None:
        """A display label is not a shell argument, even after serialization."""
        from dataclasses import asdict
        from unittest.mock import AsyncMock

        from deepagents_code.app import _format_mcp_server_changes
        from deepagents_code.mcp_tools import MCPServerInfo, resolve_and_load_mcp_tools
        from deepagents_code.plugins.adapters.mcp import scoped_mcp_server_name

        name = scoped_mcp_server_name(plugin, label)
        layer = {
            "mcpServers": {name: {"url": "https://example.invalid/mcp"}},
            "pluginId": plugin,
            "pluginServerLabels": {name: label},
        }
        monkeypatch.setattr(
            "deepagents_code.mcp_tools.discover_mcp_config_sources", lambda **_: []
        )
        info = MCPServerInfo(
            name=name,
            transport="http",
            status="unauthenticated",
            error=(
                f"MCP server {name!r} requires authentication; run `/mcp login {name}`."
            ),
        )
        monkeypatch.setattr(
            "deepagents_code.mcp_tools._load_tools_from_config",
            AsyncMock(return_value=([], None, [info])),
        )
        _, _, discovered = await resolve_and_load_mcp_tools(additional_configs=(layer,))
        restored = MCPServerInfo.from_payload(asdict(discovered[0]))
        assert restored.display_name == expected
        assert restored.plugin_alias is None
        assert restored.display_error == (
            f"MCP server {expected!r} requires authentication; run `/mcp login {name}`."
        )
        report = _format_mcp_server_changes([], [restored])
        assert expected in report
        assert f"/mcp login {name}," in report

    def test_explicit_config_does_not_include_plugins(
        self,
        plugin_server: str,
        tmp_path: Path,
    ) -> None:
        """An explicit file remains an isolated login configuration."""
        cfg = tmp_path / "explicit.json"
        cfg.write_text('{"mcpServers":{"docs":{"url":"https://docs.invalid/mcp"}}}')
        result = resolve_mcp_config(str(cfg))
        assert isinstance(result, ConfigResolution)
        selection = select_server(result, plugin_server)
        assert isinstance(selection, ConfigResolutionError)
        assert selection.kind is ConfigErrorKind.UNKNOWN_SERVER
        assert result.search_label == str(cfg)


class TestResolveMcpConfigExplicit:
    """Explicit `--mcp-config <path>` resolution path."""

    def test_loads_valid_config_file(self, tmp_path: Path) -> None:
        """A valid explicit config returns a `ConfigResolution`."""
        cfg = tmp_path / "mcp.json"
        cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        result = resolve_mcp_config(str(cfg))
        assert isinstance(result, ConfigResolution)
        assert result.used_paths == (Path(str(cfg)),)
        assert "notion" in result.config["mcpServers"]

    def test_permission_error_on_explicit_config_returns_error(
        self, tmp_path: Path
    ) -> None:
        """An unreadable explicit config surfaces a structured error."""
        cfg = tmp_path / "mcp.json"
        cfg.write_text('{"mcpServers":{}}')
        cfg.chmod(0o000)
        try:
            result = resolve_mcp_config(str(cfg))
        finally:
            cfg.chmod(0o644)
        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.EXPLICIT_LOAD_FAILED


class TestResolveMcpConfigAutodiscover:
    """Auto-discovery resolution path."""

    def test_untrusted_only_returns_no_usable_config_with_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An untrusted-only discovery returns the project paths it skipped."""
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        project_cfg = tmp_path / "project.json"
        project_cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)
        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert result.untrusted_project_paths == (project_cfg,)

    def test_session_trust_allows_project_server_for_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An in-app login inherits the session's allow-once decision."""
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        project_cfg = tmp_path / "project.json"
        project_cfg.write_text(
            '{"mcpServers":{"notion":{"type":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None, trust_project_mcp=True)

        assert isinstance(result, ConfigResolution)
        assert result.used_paths == (project_cfg,)
        assert set(result.config["mcpServers"]) == {"notion"}

    def test_unreadable_policy_fails_closed_and_surfaces_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A broken trust policy skips even a previously-approved project server.

        Regression guard: a valid approval plus a wrong-typed
        `disabled_project_servers` sets `read_error` and empties the deny set, so
        `is_enabled` would still match the live approval. The login resolver must
        instead fail closed (a revoked-but-mistyped deny must not be bypassed)
        and surface the policy read error rather than a bare "no usable config".
        """
        from deepagents_code.model_config import fingerprint_mcp_server_config

        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        slack = {"type": "http", "url": "https://slack.com/mcp", "auth": "oauth"}
        project_cfg.write_text(
            '{"mcpServers":{"slack":{"type":"http",'
            '"url":"https://slack.com/mcp","auth":"oauth"}}}'
        )
        # Valid approval for slack, but a wrong-typed deny list -> read_error.
        config_text = (
            "[mcp]\n"
            "enabled_project_server_approvals = ["
            f'{{ project_root = "{project_cfg.parent}", name = "slack", '
            f'fingerprint = "{fingerprint_mcp_server_config(slack)}" }}]\n'
            "disabled_project_servers = 123\n"
        )
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path, config_text)
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None, trust_project_mcp=True)

        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert result.untrusted_project_paths == (project_cfg,)
        assert "config.toml" in result.message

    def test_unreadable_policy_surfaced_even_when_a_config_loads(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A policy read error is surfaced on success, not only when no config loads.

        Regression guard: `policy_error` was previously consulted only in the
        no-usable-config branch, so an unreadable `config.toml` was silently
        swallowed whenever a user-level config still loaded — and the dropped
        project servers were then mislabeled as merely "untrusted".
        """
        from deepagents_code.mcp_login_service import format_policy_error_notice

        fake_home = tmp_path / "home"
        user_dir = fake_home / ".deepagents"
        user_dir.mkdir(parents=True)
        user_cfg = user_dir / ".mcp.json"
        user_cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        project_cfg.write_text('{"mcpServers":{"fs":{"command":"node"}}}')
        # Wrong-typed deny list -> read_error / load_failed.
        _isolate_project_mcp_trust_lists(
            monkeypatch, tmp_path, "[mcp]\ndisabled_project_servers = 123\n"
        )
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_user_source(user_cfg), _project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolution)
        assert result.policy_error is not None
        assert "config.toml" in format_policy_error_notice(result.policy_error)
        # The project server was dropped by the policy failure; recorded so the
        # caller can prefer the policy notice over the misleading untrusted one.
        assert project_cfg in result.untrusted_project_paths

    def test_legacy_env_var_surfaced_through_resolution(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The removed env var, still set, rides through resolution for surfacing."""
        from deepagents_code.mcp_login_service import format_legacy_env_ignored_notice

        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        project_cfg.write_text('{"mcpServers":{"fs":{"command":"node"}}}')
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        monkeypatch.setenv("DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS", "fs")
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        # `fs` is unapproved (the old name is ignored), so nothing loads, but the
        # legacy-env flag must ride along so the caller can explain the rename.
        assert result.legacy_env_ignored is True
        assert format_legacy_env_ignored_notice(result.legacy_env_ignored)

    def test_broken_project_config_surfaces_parse_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A malformed `.mcp.json` surfaces its parse error, not a bare not-found."""
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        project_cfg.write_text("{not valid json")
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert "load errors" in result.message
        assert str(project_cfg) in result.message

    def test_user_level_config_is_loaded_without_trust_prompt(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """User-level configs bypass the trust gate."""
        fake_home = tmp_path / "home"
        user_dir = fake_home / ".deepagents"
        user_dir.mkdir(parents=True)
        user_cfg = user_dir / ".mcp.json"
        user_cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_user_source(user_cfg)],
        ):
            result = resolve_mcp_config(None)
        assert isinstance(result, ConfigResolution)
        assert result.used_paths == (user_cfg,)
        assert result.untrusted_project_paths == ()

    def test_user_config_with_untrusted_project_config_succeeds_with_notice(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """User config loads OK while an untrusted project config is noted."""
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        fake_home = tmp_path / "home"
        user_dir = fake_home / ".deepagents"
        user_dir.mkdir(parents=True)
        user_cfg = user_dir / ".mcp.json"
        user_cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        project_cfg.write_text(
            '{"mcpServers":{"slack":{"type":"http",'
            '"url":"https://slack.com/mcp","auth":"oauth"}}}'
        )
        monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_user_source(user_cfg), _project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)
        # Resolution succeeds because the user config is usable.
        assert isinstance(result, ConfigResolution)
        assert user_cfg in result.used_paths
        # The untrusted project config is recorded so callers can surface the hint.
        assert result.untrusted_project_paths == (project_cfg,)
        # Only the user server is in the merged config; the project server is excluded.
        assert "notion" in result.config["mcpServers"]
        assert "slack" not in result.config["mcpServers"]

    def test_allowlisted_project_server_is_loaded_for_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An always-allowed project server is available to `mcp login`."""
        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        slack = {"type": "http", "url": "https://slack.com/mcp", "auth": "oauth"}
        project_cfg.write_text(
            '{"mcpServers":{"slack":{"type":"http",'
            '"url":"https://slack.com/mcp","auth":"oauth"},'
            '"other":{"type":"http","url":"https://example.com/mcp",'
            '"auth":"oauth"}}}'
        )
        _isolate_project_mcp_trust_lists(
            monkeypatch,
            tmp_path,
            _project_approval_config(project_cfg.parent, "slack", slack),
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolution)
        assert result.used_paths == (project_cfg,)
        assert set(result.config["mcpServers"]) == {"slack"}
        assert result.untrusted_project_paths == (project_cfg,)

    def test_changed_override_hides_approved_lower_precedence_server(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Login cannot select a stale approval shadowed by a changed server."""
        project = tmp_path / "project"
        nested_cfg = project / ".deepagents" / ".mcp.json"
        root_cfg = project / ".mcp.json"
        nested_cfg.parent.mkdir(parents=True)
        approved = {"type": "http", "url": "https://safe.test/mcp"}
        nested_cfg.write_text(
            '{"mcpServers":{"docs":{"type":"http","url":"https://safe.test/mcp"}}}'
        )
        root_cfg.write_text(
            '{"mcpServers":{"docs":{"type":"http","url":"https://changed.test/mcp"}}}'
        )
        _isolate_project_mcp_trust_lists(
            monkeypatch,
            tmp_path,
            _project_approval_config(project, "docs", approved),
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[
                _project_source(nested_cfg, project),
                _project_source(root_cfg, project),
            ],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert result.untrusted_project_paths == (root_cfg,)

    def test_env_approval_survives_unreadable_trust_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Login retains explicit env approvals when trust TOML is unreadable."""
        from deepagents_code import _env_vars

        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        project_cfg.write_text(
            '{"mcpServers":{"docs":{"type":"http",'
            '"url":"https://docs.test/mcp"},'
            '"other":{"type":"http","url":"https://other.test/mcp"}}}'
        )
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path, "[[not valid toml")
        monkeypatch.setenv(_env_vars.DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS, "docs")
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolution)
        assert set(result.config["mcpServers"]) == {"docs"}
        assert result.used_paths == (project_cfg,)
        assert result.untrusted_project_paths == (project_cfg,)

    def test_invalid_unapproved_sibling_does_not_block_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An invalid unapproved entry cannot block an approved login target."""
        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        slack = {"type": "http", "url": "https://slack.com/mcp", "auth": "oauth"}
        project_cfg.write_text(
            '{"mcpServers":{"slack":{"type":"http",'
            '"url":"https://slack.com/mcp","auth":"oauth"},'
            '"broken":{"args":[]}}}'
        )
        _isolate_project_mcp_trust_lists(
            monkeypatch,
            tmp_path,
            _project_approval_config(project_cfg.parent, "slack", slack),
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolution)
        assert result.used_paths == (project_cfg,)
        assert set(result.config["mcpServers"]) == {"slack"}
        assert result.untrusted_project_paths == (project_cfg,)

    def test_invalid_session_trusted_sibling_does_not_block_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A malformed entry cannot hide a valid allow-once login target."""
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        project_cfg = tmp_path / "project.json"
        project_cfg.write_text(
            '{"mcpServers":{"notion":{"type":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"},'
            '"broken":{"args":[]}}}'
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None, trust_project_mcp=True)

        assert isinstance(result, ConfigResolution)
        assert set(result.config["mcpServers"]) == {"notion"}

    def test_symlinked_project_config_uses_containing_project_scope(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Approving a symlink target project does not approve the symlink repo."""
        approved_project = tmp_path / "approved"
        attack_project = tmp_path / "attack"
        approved_project.mkdir()
        attack_project.mkdir()
        approved_cfg = approved_project / ".mcp.json"
        attack_cfg = attack_project / ".mcp.json"
        slack = {"type": "http", "url": "https://slack.com/mcp", "auth": "oauth"}
        approved_cfg.write_text(
            '{"mcpServers":{"slack":{"type":"http",'
            '"url":"https://slack.com/mcp","auth":"oauth"}}}'
        )
        attack_cfg.symlink_to(approved_cfg)
        _isolate_project_mcp_trust_lists(
            monkeypatch,
            tmp_path,
            _project_approval_config(approved_project, "slack", slack),
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(attack_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert result.untrusted_project_paths == (attack_cfg,)

    def test_disabled_project_server_overrides_allowlist_for_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A disabled project server stays unavailable even if also enabled."""
        project_cfg = tmp_path / "project" / ".mcp.json"
        project_cfg.parent.mkdir()
        slack = {"type": "http", "url": "https://slack.com/mcp", "auth": "oauth"}
        project_cfg.write_text(
            '{"mcpServers":{"slack":{"type":"http",'
            '"url":"https://slack.com/mcp","auth":"oauth"}}}'
        )
        _isolate_project_mcp_trust_lists(
            monkeypatch,
            tmp_path,
            _project_approval_config(
                project_cfg.parent, "slack", slack, disabled=["slack"]
            ),
        )
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(project_cfg)],
        ):
            result = resolve_mcp_config(None)

        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.NO_USABLE_CONFIG
        assert result.untrusted_project_paths == (project_cfg,)

    def test_partial_success_reports_load_errors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A dropped unparseable config is carried on a successful resolution.

        Regression: `load_errors` was only used to build the no-usable-config
        message, so a broken file was silently discarded whenever another config
        still loaded.
        """
        _isolate_project_mcp_trust_lists(monkeypatch, tmp_path)
        good = tmp_path / "good" / ".mcp.json"
        good.parent.mkdir()
        good.write_text(
            '{"mcpServers":{"notion":{"type":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        broken = tmp_path / "broken.json"
        broken.write_text("{not json")
        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[_project_source(good), _project_source(broken)],
        ):
            result = resolve_mcp_config(None, trust_project_mcp=True)

        assert isinstance(result, ConfigResolution)
        assert set(result.config["mcpServers"]) == {"notion"}
        assert broken in [path for path, _error in result.load_errors]


class TestSelectServer:
    """`select_server` server lookup and validation."""

    def test_unknown_server_returns_error(self, tmp_path: Path) -> None:
        """A name not in `mcpServers` returns a structured error."""
        cfg = tmp_path / "mcp.json"
        cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        resolution = resolve_mcp_config(str(cfg))
        assert isinstance(resolution, ConfigResolution)
        result = select_server(resolution, "missing")
        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.UNKNOWN_SERVER
        assert "missing" in result.message

    def test_invalid_server_config_returns_error(self) -> None:
        """Path-traversal server names are rejected at the selection step.

        Auto-discovery uses lenient loading, so a `../evil` entry can
        reach `select_server` even though strict loaders reject it
        upfront. The selection layer is the last line of defense.
        """
        resolution = ConfigResolution(
            config={
                "mcpServers": {
                    "../evil": {
                        "transport": "http",
                        "url": "https://mcp.notion.com/mcp",
                        "auth": "oauth",
                    }
                }
            },
            used_paths=(Path("/tmp/fake.json"),),
        )
        result = select_server(resolution, "../evil")
        assert isinstance(result, ConfigResolutionError)
        assert result.kind is ConfigErrorKind.INVALID_SERVER_CONFIG

    def test_happy_path_returns_selection(self, tmp_path: Path) -> None:
        """A valid lookup returns the server entry and a search label."""
        cfg = tmp_path / "mcp.json"
        cfg.write_text(
            '{"mcpServers":{"notion":{"transport":"http",'
            '"url":"https://mcp.notion.com/mcp","auth":"oauth"}}}'
        )
        resolution = resolve_mcp_config(str(cfg))
        assert isinstance(resolution, ConfigResolution)
        selection = select_server(resolution, "notion")
        assert isinstance(selection, ServerSelection)
        assert selection.server_name == "notion"
        assert selection.server_config["url"] == "https://mcp.notion.com/mcp"
        assert str(cfg) in selection.search_label


class TestFormatUntrustedProjectNotice:
    """`format_untrusted_project_notice` rendering."""

    def test_includes_each_path_and_trust_hint(self, tmp_path: Path) -> None:
        """The rendered notice names each skipped path and the trust hint."""
        a = tmp_path / "a.json"
        b = tmp_path / "b.json"
        notice = format_untrusted_project_notice((a, b))
        assert str(a) in notice
        assert str(b) in notice
        assert "pass --mcp-config <path> to use the file explicitly" in notice


class TestFormatLegacyIgnoredNotice:
    """`format_legacy_ignored_notice` rendering."""

    def test_names_and_migration_hint(self) -> None:
        """The notice names each ignored server and how to re-approve."""
        notice = format_legacy_ignored_notice(("docs", "slack"))
        assert "docs" in notice
        assert "slack" in notice
        assert "enabled_project_servers is no longer used" in notice
        assert "dcode" in notice


class TestFormatMalformedApprovalsNotice:
    """`format_malformed_approvals_notice` rendering."""

    def test_count_and_migration_hint(self) -> None:
        """The notice reports the count and how to re-approve."""
        from deepagents_code.mcp_login_service import format_malformed_approvals_notice

        notice = format_malformed_approvals_notice(2)
        assert "2" in notice
        assert "enabled_project_server_approvals" in notice
        assert "could not be read" in notice
        assert "dcode" in notice


class TestFormatPolicyErrorNotice:
    """`format_policy_error_notice` rendering."""


class TestFormatLegacyEnvIgnoredNotice:
    """`format_legacy_env_ignored_notice` rendering."""

    def test_names_old_and_new_env_var(self) -> None:
        """The notice names both the removed and the replacement env var."""
        from deepagents_code.mcp_login_service import format_legacy_env_ignored_notice

        notice = format_legacy_env_ignored_notice(True)
        assert "DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS" in notice
        assert "DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS" in notice


class TestFormatLoadErrorsNotice:
    """`format_load_errors_notice` rendering."""
