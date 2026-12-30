"""UI-agnostic helpers for resolving an MCP login target.

The MCP login flow historically inlined config discovery, trust gating,
shape validation, and `print()`-based error reporting. The TUI cannot
consume those print statements, so this module extracts the same logic
into pure functions that return structured results (`ConfigResolution`,
`ServerSelection`) plus a typed `ConfigResolutionError`. Callers decide
how to render those results.

No `print()` calls live in this module. No imports happen at module
top level beyond `dataclasses`/`typing`/`pathlib` so the CLI fast path
stays cheap; the actual config loaders are imported inside the
functions that need them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from deepagents_code.mcp_auth import McpServerSpec


class ConfigErrorKind(StrEnum):
    """Discriminator for `ConfigResolutionError` reasons.

    Only `NO_CONFIG_FOUND` maps to exit code 2 in the `mcp login` CLI
    handlers (`run_mcp_login`, `run_mcp_login_list`); all other kinds map to
    exit code 1. The TUI surface translates them into in-app status messages.
    """

    EXPLICIT_LOAD_FAILED = "explicit_load_failed"
    """The `--mcp-config` path could not be parsed."""

    NO_CONFIG_FOUND = "no_config_found"
    """Auto-discovery returned zero candidate paths."""

    NO_USABLE_CONFIG = "no_usable_config"
    """Discovered paths existed but none could be loaded successfully."""

    UNKNOWN_SERVER = "unknown_server"
    """The selected server is not present in the resolved config."""

    INVALID_SERVER_CONFIG = "invalid_server_config"
    """The selected server's entry failed shape validation."""


@dataclass(frozen=True)
class ConfigResolutionError:
    """Structured error returned when a login target cannot be resolved."""

    kind: ConfigErrorKind
    """Reason category — callers translate this into UI text or exit codes."""

    message: str
    """Plain-text description suitable for direct display to the user."""

    untrusted_project_paths: tuple[Path, ...] = ()
    """Project-level configs with server entries skipped by the trust gate.

    Populated when at least one discovered project config had server entries
    skipped during auto-discovery (unapproved, disabled, or because the user's
    trust policy could not be read), regardless of `kind`. Callers can surface a
    "skipping untrusted project servers" hint alongside the primary error.
    """

    legacy_ignored: tuple[str, ...] = ()
    """Names found in a legacy `[mcp].enabled_project_servers` list, sorted.

    Mirrors `resolve_and_load_mcp_tools`: non-empty means the user relied on the
    removed flat allowlist, so those servers silently stopped loading. Callers
    should surface the migration hint so this non-interactive path explains the
    change instead of the servers just vanishing.
    """

    policy_error: str | None = None
    """Set when the user's trust policy (`config.toml`) could not be read.

    When non-`None`, project servers were dropped because the policy failed to
    load — not because they were unapproved — so callers should surface this
    reason instead of the misleading `untrusted_project_paths` notice. On this
    error type `message` already embeds it; callers use the field only to
    suppress the misleading untrusted notice.
    """

    legacy_env_ignored: bool = False
    """`True` when the removed `DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS` env
    var is set. Twin of `legacy_ignored` for the env surface; see
    `format_legacy_env_ignored_notice`."""

    malformed_approvals: int = 0
    """Count of persisted `[mcp].enabled_project_server_approvals` rows dropped as
    malformed. Non-zero means a saved approval could not be read, so its server
    silently stopped pre-approving; surfaced for parity with `legacy_ignored`.
    See `format_malformed_approvals_notice`."""


@dataclass(frozen=True)
class ConfigResolution:
    """Successful resolution of a merged MCP config for login."""

    config: dict[str, Any]
    """The merged `mcpServers`-shaped config dict."""

    used_paths: tuple[Path, ...]
    """Paths whose contents were merged into `config`, in precedence order."""

    untrusted_project_paths: tuple[Path, ...] = ()
    """Project-level configs with server entries skipped by the trust gate."""

    legacy_ignored: tuple[str, ...] = ()
    """Names from a legacy `[mcp].enabled_project_servers` list, now ignored.

    See `ConfigResolutionError.legacy_ignored`; surfaced even on success because
    the requested server may load while other legacy-listed servers do not.
    """

    policy_error: str | None = None
    """Set when the user's trust policy could not be read (fail-closed).

    Non-`None` even on a successful resolution — user-level configs and any
    `DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS` env names still load, but scoped
    project approvals were discarded. Surfaced so the read failure is never
    silently swallowed just because some other config remained usable. See
    `ConfigResolutionError.policy_error`.
    """

    legacy_env_ignored: bool = False
    """`True` when the removed `DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS` env
    var is set. See `ConfigResolutionError.legacy_env_ignored`."""

    malformed_approvals: int = 0
    """Count of persisted approval rows dropped as malformed. Surfaced even on
    success because the requested server may load while a corrupt sibling
    approval does not. See `ConfigResolutionError.malformed_approvals`."""

    load_errors: tuple[tuple[Path, str], ...] = ()
    """Discovered config files that failed to parse or validate, `(path, error)`.

    Surfaced even on success: a broken project `.mcp.json` (or an approved
    server that fails per-server validation) can be dropped while another
    discovered config still loads. Reporting it here matches
    `resolve_and_load_mcp_tools`, which emits the same failures as
    `status="error"` rows rather than swallowing them. On `ConfigResolutionError`
    the reason is already embedded in `message`, so the field lives only here.
    See `format_load_errors_notice`."""

    plugin_labels: dict[str, str] = field(default_factory=dict, kw_only=True)
    """Display names for plugin servers, including those without aliases."""

    plugin_aliases: dict[str, str] = field(default_factory=dict, kw_only=True)
    """Scoped server names mapped to readable login arguments."""

    includes_plugins: bool = field(default=False, kw_only=True)
    """Whether enabled plugins contributed to the merged configuration."""

    def __post_init__(self) -> None:
        """Require at least one file or plugin configuration source.

        Raises:
            ValueError: If neither files nor plugins contributed configuration.
        """
        if not self.used_paths and not self.includes_plugins:
            msg = "ConfigResolution must have at least one file or plugin source"
            raise ValueError(msg)

    @property
    def search_label(self) -> str:
        """Human-readable join of the sources backing this resolution."""
        labels = [str(path) for path in self.used_paths]
        if self.includes_plugins:
            labels.append("enabled plugins")
        return ", ".join(labels)


@dataclass(frozen=True)
class ServerSelection:
    """Resolved server config plus enough context for error messages."""

    server_name: str
    """Selected MCP server name (matches an `mcpServers` key)."""

    server_config: McpServerSpec
    """Validated server config payload for `mcp_auth.login`."""

    search_label: str = ""
    """Where the config came from — used in not-found errors."""

    def __post_init__(self) -> None:
        """Enforce the non-empty `server_name` invariant.

        Raises:
            ValueError: If `server_name` is empty.
        """
        if not self.server_name:
            msg = "ServerSelection.server_name must not be empty"
            raise ValueError(msg)


def resolve_mcp_config(
    config_path: str | None,
    *,
    trust_project_mcp: bool | None = None,
) -> ConfigResolution | ConfigResolutionError:
    """Resolve an MCP config dict for login without printing anything.

    Args:
        config_path: Explicit `--mcp-config` path, or `None` for auto-discovery.
        trust_project_mcp: Whether project configs have whole-config trust for
            the current session. Persisted approvals and denials still apply.

    Returns:
        A `ConfigResolution` on success, or a `ConfigResolutionError`
            describing why no usable config could be assembled.
    """
    from deepagents_code.mcp_tools import (
        MCPConfigSources,
        _drop_invalid_mcp_config_servers,
        _load_mcp_config_top_level_with_error,
        _merge_mcp_configs_with_sources,
        _resolve_project_config_base,
        discover_mcp_config_sources,
        filter_trusted_project_servers,
        load_mcp_config,
        load_mcp_config_with_error,
        merge_mcp_configs,
    )

    if config_path is not None:
        try:
            config = load_mcp_config(config_path)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            return ConfigResolutionError(
                kind=ConfigErrorKind.EXPLICIT_LOAD_FAILED,
                message=f"Failed to load MCP config {config_path}: {exc}",
            )
        return ConfigResolution(
            config=config,
            used_paths=(Path(config_path),),
        )

    from deepagents_code.plugins.adapters.mcp import (
        discover_plugin_mcp_configs,
        plugin_server_names,
    )

    found = discover_mcp_config_sources()
    plugin_project_root = _resolve_project_config_base(None)
    plugin_configs = discover_plugin_mcp_configs(project_dir=plugin_project_root)
    if not found and not plugin_configs:
        return ConfigResolutionError(
            kind=ConfigErrorKind.NO_CONFIG_FOUND,
            message=(
                "No MCP config file found in any auto-discovered location. "
                "Pass --mcp-config <path>, or run `dcode mcp login --help` "
                "to see the search paths and config format."
            ),
        )

    sources = MCPConfigSources.from_sources(found)
    user_paths = sources.user_paths
    project_paths = sources.project_paths
    project_roots = sources.project_roots
    configs: list[dict[str, Any]] = []
    used_paths: list[Path] = []
    untrusted: tuple[Path, ...] = ()
    # Parse failures of discovered files, surfaced when nothing usable remains
    # so the user is told *why* (mirrors resolve_and_load_mcp_tools) instead of
    # a bare "no usable config" that hides a JSON syntax error.
    load_errors: list[tuple[Path, str]] = []
    policy_error: str | None = None
    legacy_ignored: tuple[str, ...] = ()
    legacy_env_ignored = False
    malformed_approvals = 0

    for path in user_paths:
        loaded, error = load_mcp_config_with_error(path)
        if loaded is not None:
            configs.append(loaded)
            used_paths.append(path)
        elif error is not None:
            load_errors.append((path, error))

    includes_plugins = False
    if plugin_configs or project_paths:
        from deepagents_code.model_config import load_mcp_server_trust_lists

        trust_lists = load_mcp_server_trust_lists()
        legacy_ignored = tuple(sorted(trust_lists.legacy_ignored))
        legacy_env_ignored = trust_lists.legacy_env_ignored
        malformed_approvals = trust_lists.malformed_approvals
        untrusted_paths: list[Path] = []
        if trust_lists.load_failed:
            # Whole-config trust and scoped TOML approvals fail closed. The
            # trust-list loader has already discarded scoped approvals while
            # retaining names explicitly enabled through the readable env var.
            policy_error = trust_lists.read_error
        for plugin_config in plugin_configs:
            plugin_servers = plugin_config.get("mcpServers")
            if not isinstance(plugin_servers, dict):
                continue
            plugin_kept = filter_trusted_project_servers(
                plugin_servers,
                trust_lists,
                project_root=plugin_project_root,
                config_trusted=not trust_lists.load_failed,
            )
            if plugin_kept:
                configs.append({**plugin_config, "mcpServers": plugin_kept})
                includes_plugins = True

        config_trusted = trust_project_mcp is True and not trust_lists.load_failed
        loaded_projects: list[tuple[Path, dict[str, Any]]] = []
        for path in project_paths:
            loaded, error = _load_mcp_config_top_level_with_error(path)
            if loaded is not None:
                loaded_projects.append((path, loaded))
            elif error is not None:
                load_errors.append((path, error))

        if loaded_projects:
            project_config, server_sources = _merge_mcp_configs_with_sources(
                loaded_projects
            )
            servers = project_config["mcpServers"]
            kept: dict[str, Any] = {}
            for name, server in servers.items():
                source = server_sources[name]
                # Indexed, not `.get`: see `MCPConfigSources.project_roots`.
                project_root = project_roots[source]
                kept.update(
                    filter_trusted_project_servers(
                        {name: server},
                        trust_lists,
                        project_root=project_root,
                        config_trusted=config_trusted,
                    )
                )

            if kept:
                filtered = {**project_config, "mcpServers": kept}
                valid, errors = _drop_invalid_mcp_config_servers(filtered)
                for name, error in errors.items():
                    load_errors.append((server_sources[name], error))
                if valid["mcpServers"]:
                    configs.append(valid)
                    kept_sources = {
                        server_sources[name] for name in valid["mcpServers"]
                    }
                    used_paths.extend(
                        path for path in project_paths if path in kept_sources
                    )

            dropped_sources = {
                server_sources[name] for name in servers if name not in kept
            }
            untrusted_paths.extend(
                path for path in project_paths if path in dropped_sources
            )
        untrusted = tuple(untrusted_paths)

    if not configs:
        if policy_error is not None:
            message = _policy_error_message(policy_error)
        elif load_errors:
            detail = "; ".join(f"{path}: {error}" for path, error in load_errors)
            message = f"No usable MCP config found (load errors: {detail})"
        else:
            found_labels = [str(source.path) for source in found]
            if plugin_configs:
                found_labels.append("enabled plugins")
            message = f"No usable MCP config found in: {', '.join(found_labels)}"
        return ConfigResolutionError(
            kind=ConfigErrorKind.NO_USABLE_CONFIG,
            message=message,
            untrusted_project_paths=untrusted,
            legacy_ignored=legacy_ignored,
            policy_error=policy_error,
            legacy_env_ignored=legacy_env_ignored,
            malformed_approvals=malformed_approvals,
        )

    merged = merge_mcp_configs(configs)
    labels, aliases = plugin_server_names(plugin_configs, merged["mcpServers"])
    return ConfigResolution(
        config=merged,
        plugin_labels=labels,
        plugin_aliases=aliases,
        used_paths=tuple(used_paths),
        includes_plugins=includes_plugins,
        untrusted_project_paths=untrusted,
        legacy_ignored=legacy_ignored,
        policy_error=policy_error,
        legacy_env_ignored=legacy_env_ignored,
        malformed_approvals=malformed_approvals,
        load_errors=tuple(load_errors),
    )


def select_server(
    resolution: ConfigResolution,
    server: str,
) -> ServerSelection | ConfigResolutionError:
    """Pull `server` out of a resolved config and validate its shape.

    Args:
        resolution: A successful `resolve_mcp_config` result.
        server: Target server name as supplied by the user.

    Returns:
        A `ServerSelection` on success, or a `ConfigResolutionError`
            describing why the server entry is unusable.
    """
    from deepagents_code.mcp_tools import _validate_server_config

    servers = resolution.config.get("mcpServers", {})
    aliases = resolution.plugin_aliases
    if server not in servers:
        server = next(
            (name for name, alias in aliases.items() if alias == server), server
        )
    if server not in servers:
        known = sorted(aliases.get(name, name) for name in servers)
        return ConfigResolutionError(
            kind=ConfigErrorKind.UNKNOWN_SERVER,
            message=(
                f"Server {server!r} not found in {resolution.search_label}. "
                f"Known servers: {known}"
            ),
        )

    try:
        _validate_server_config(server, servers[server])
    except (TypeError, ValueError) as exc:
        return ConfigResolutionError(
            kind=ConfigErrorKind.INVALID_SERVER_CONFIG,
            message=f"Invalid MCP server config for {server!r}: {exc}",
        )

    return ServerSelection(
        server_name=server,
        server_config=servers[server],
        search_label=resolution.search_label,
    )


def _policy_error_message(policy_error: str) -> str:
    """Return the user-facing message for an unreadable trust policy."""
    from deepagents_code._paths import PATHS

    config_display = PATHS.display(PATHS.profile.config_file)
    return (
        f"Refusing to trust project MCP servers: {policy_error}. Fix "
        f"{config_display}, or pass --mcp-config <path> to load "
        "a file explicitly."
    )


def format_policy_error_notice(policy_error: str | None) -> str:
    """Build the CLI-style hint for an unreadable user trust policy.

    Surfaced by `dcode mcp login` so a `config.toml` read failure is never
    swallowed just because a user-level config or an env-enabled server still
    loaded — and so the reason is not misattributed to an "untrusted project"
    when the real fix is repairing `config.toml`.

    Args:
        policy_error: The read-failure reason, or `None` when the policy loaded.

    Returns:
        A single-line user-facing string. Empty when `policy_error` is `None`.
    """
    if policy_error is None:
        return ""
    return _policy_error_message(policy_error)


def format_untrusted_project_notice(paths: tuple[Path, ...]) -> str:
    """Build the CLI-style hint string for skipped project server entries.

    Args:
        paths: Project configs with entries skipped during resolution.

    Returns:
        A single-line user-facing string. Empty when `paths` is empty.
    """
    if not paths:
        return ""
    skipped = ", ".join(str(path) for path in paths)
    return (
        "Skipping untrusted project MCP server entries "
        f"(not yet approved or disabled): {skipped}. "
        "Approve them by running `dcode` in this project, or "
        "pass --mcp-config <path> to use the file explicitly."
    )


def format_legacy_ignored_notice(names: tuple[str, ...]) -> str:
    """Build the CLI-style hint for servers dropped by the legacy-key removal.

    Mirrors the `resolve_and_load_mcp_tools` migration message so
    non-interactive `dcode mcp login` explains why a previously allowlisted
    server stopped loading instead of leaving it to vanish silently.

    Args:
        names: Server names found in a legacy `[mcp].enabled_project_servers`
            list, now ignored.

    Returns:
        A single-line user-facing string. Empty when `names` is empty.
    """
    if not names:
        return ""
    ignored = ", ".join(names)
    return (
        "[mcp].enabled_project_servers is no longer used; re-approve by "
        f"running `dcode` in this project to keep loading: {ignored}"
    )


def format_legacy_env_ignored_notice(legacy_env_ignored: bool) -> str:
    """Build the CLI-style hint for the renamed, now-ignored env var.

    Mirrors `format_legacy_ignored_notice` for the env surface so a user who
    still exports `DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS` learns it was
    renamed instead of its servers silently ceasing to pre-approve.

    Args:
        legacy_env_ignored: Whether the removed env var is set.

    Returns:
        A single-line user-facing string. Empty when the flag is `False`.
    """
    if not legacy_env_ignored:
        return ""
    return (
        "DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS is no longer used; it was "
        "renamed to DEEPAGENTS_CODE_DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS"
    )


def format_malformed_approvals_notice(count: int) -> str:
    """Build the CLI-style hint for dropped malformed saved approvals.

    Mirrors `format_legacy_ignored_notice` so non-interactive `dcode mcp login`
    explains why a previously-approved server stopped loading (a corrupt saved
    approval) instead of leaving it to vanish silently.

    Args:
        count: Number of `[mcp].enabled_project_server_approvals` rows dropped as
            malformed.

    Returns:
        A single-line user-facing string. Empty when `count` is zero.
    """
    if count <= 0:
        return ""
    entry_word = "entry" if count == 1 else "entries"
    return (
        f"{count} [mcp].enabled_project_server_approvals {entry_word} could not "
        "be read and were ignored; re-approve by running `dcode` in this project "
        "to keep loading affected servers"
    )


def format_load_errors_notice(load_errors: tuple[tuple[Path, str], ...]) -> str:
    """Build the CLI-style hint for discovered configs that failed to load.

    Surfaced by `dcode mcp login` on a partially successful resolution so a
    broken `.mcp.json` is reported instead of silently dropped while another
    config still loads — matching the runtime loader
    (`resolve_and_load_mcp_tools`), which emits the same failures as error rows.

    Args:
        load_errors: `(path, error)` pairs for configs that failed to parse or
            validate.

    Returns:
        A user-facing string, one line per failure. Empty when `load_errors` is
            empty.
    """
    if not load_errors:
        return ""
    return "\n".join(
        f"Ignoring MCP config {path}: {error}" for path, error in load_errors
    )


__all__ = [
    "ConfigErrorKind",
    "ConfigResolution",
    "ConfigResolutionError",
    "ServerSelection",
    "format_legacy_env_ignored_notice",
    "format_legacy_ignored_notice",
    "format_load_errors_notice",
    "format_malformed_approvals_notice",
    "format_policy_error_notice",
    "format_untrusted_project_notice",
    "resolve_mcp_config",
    "select_server",
]
