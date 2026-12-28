"""Data models for plugins."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from deepagents_code.json_types import JsonObject, JsonValue  # noqa: TC001, F401

if TYPE_CHECKING:
    from pathlib import Path

MarketplaceSourceType = Literal["directory", "file", "github", "git", "url"]
ExternalPluginRepositorySourceType = Literal["github", "git-subdir", "url"]
UnsupportedComponent = Literal["agents", "commands"]
"""Plugin component directory that `deepagents-code` does not load."""


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalMarketplaceSource:
    """Local directory or JSON file used as a marketplace source."""

    source_type: Literal["directory", "file"]
    value: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RepositoryMarketplaceSource:
    """GitHub or Git repository used as a marketplace source.

    `ref` selects an optional branch or tag. Commit SHA checkout is not part of
    the shallow-clone flow.
    """

    source_type: Literal["github", "git"]
    value: str
    ref: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class UrlMarketplaceSource:
    """Marketplace manifest downloaded from an HTTP URL."""

    source_type: Literal["url"]
    value: str


MarketplaceSource = (
    LocalMarketplaceSource | RepositoryMarketplaceSource | UrlMarketplaceSource
)


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginManifest:
    """Parsed plugin manifest.

    Attributes:
        name: Plugin name from the manifest, or `None` for manifest-less plugins.
        display_name: Optional human-readable label from `displayName`.
        version: Version string from the plugin manifest.
        component_paths: Validated skill, MCP, and hook paths keyed by component
            name.
        inline_mcp: Inline MCP servers declared in the manifest.
        inline_hooks: Inline hook configuration declared in the manifest, in
            `hooks.json` document form.
        python_extensions: Python extension entry files declared in dcode's
            namespaced manifest settings.
        auto_update: Whether this plugin permits automatic updates.
    """

    name: str | None
    version: str | None
    component_paths: dict[str, tuple[Path, ...]]
    inline_mcp: JsonObject
    inline_hooks: JsonObject = field(default_factory=dict)
    python_extensions: tuple[Path, ...] = ()
    display_name: str | None = None
    auto_update: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ComponentInventory:
    """Inventory of supported plugin components.

    `unsupported` lists plugin component directories that `deepagents-code` does
    not load (e.g. `agents/`, `commands/`).
    """

    skills: tuple[Path, ...] = ()
    mcp_files: tuple[Path, ...] = ()
    hook_files: tuple[Path, ...] = ()
    unsupported: tuple[UnsupportedComponent, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginInstance:
    """A discovered plugin ready to feed dcode adapters.

    Attributes:
        plugin_id: Stable id in `{name}@{marketplace}` form.
        name: Plugin namespace name.
        marketplace: Parent marketplace used for identity and namespacing.
        version: Version declared by the plugin manifest, if any.
        root: Plugin root directory.
        data_dir: Writable data directory for this plugin.
        manifest: Parsed manifest, if any.
        inventory: Component inventory.
    """

    plugin_id: str
    name: str
    marketplace: str
    version: str | None
    root: Path
    data_dir: Path
    manifest: PluginManifest | None
    inventory: ComponentInventory

    def __post_init__(self) -> None:
        """Validate the canonical plugin identity.

        Raises:
            ValueError: If `plugin_id` disagrees with `name` and `marketplace`.
        """
        expected = f"{self.name}@{self.marketplace}"
        if self.plugin_id != expected:
            msg = f"Plugin id {self.plugin_id!r} does not match {expected!r}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalPluginSource:
    """A plugin stored relative to its marketplace."""

    source_type: Literal["local"]
    path: str


@dataclass(frozen=True, slots=True, kw_only=True)
class GithubPluginSource:
    """A plugin sourced from a GitHub repository."""

    source_type: Literal["github"]
    repo: str
    ref: str | None = None
    path: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class GitSubdirectoryPluginSource:
    """A plugin sourced from a subdirectory in a Git repository."""

    source_type: Literal["git-subdir"]
    url: str
    ref: str | None = None
    path: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UrlPluginSource:
    """A plugin sourced from a Git repository URL."""

    source_type: Literal["url"]
    url: str
    ref: str | None = None
    path: str | None = None


PluginSource = (
    LocalPluginSource
    | GithubPluginSource
    | GitSubdirectoryPluginSource
    | UrlPluginSource
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MarketplacePluginEntry:
    """A catalog entry from a marketplace manifest."""

    name: str
    source: PluginSource
    description: str | None = None
    author: str | JsonObject | None = None
    display_name: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginMarketplace:
    """A parsed marketplace manifest."""

    name: str
    root: Path
    manifest_path: Path
    metadata: JsonObject
    plugins: tuple[MarketplacePluginEntry, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class MarketplaceRecord:
    """Persisted marketplace source record."""

    name: str
    source_type: MarketplaceSourceType
    source: str
    install_location: str
    ref: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InstalledPluginEntry:
    """Install record for a plugin.

    `version` is the value declared by the plugin manifest, if any.
    """

    install_path: str
    version: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class BrokenPluginInstall:
    """An enabled, registered plugin whose installed files are missing.

    Attributes:
        plugin_id: Plugin id in `{name}@{marketplace}` form.
        install_path: Registered install path, kept for debug diagnostics only.
    """

    plugin_id: str
    install_path: str

    @property
    def message(self) -> str:
        """Concise, user-facing description of the problem and how to fix it."""
        return (
            f"Plugin {self.plugin_id} needs repair: its installed files are "
            "missing, so its tools are unavailable. Reinstall or disable it "
            "from /plugins."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginDiscoveryResult:
    """Result from plugin discovery.

    `broken` lists enabled plugins whose installed files are missing. They are
    reported separately from `warnings` so callers can present them once with
    repair guidance instead of repeating an internal warning per consumer.
    """

    plugins: tuple[PluginInstance, ...]
    warnings: tuple[str, ...] = ()
    broken: tuple[BrokenPluginInstall, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginUpdate:
    """A marketplace plugin version that differs from the installed one."""

    plugin_id: str
    installed_version: str | None
    available_version: str

    @property
    def installed_label(self) -> str:
        """Installed version for display, or `unversioned` when it has none."""
        return self.installed_version or "unversioned"


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginUpdateResult:
    """Outcome of checking installed plugins against their marketplaces.

    Attributes:
        updated: Plugins whose newer version was installed.
        available: Plugins with a newer version that was not installed.
        newly_available: Subset of `available` not reported by a previous check.
        unversioned: Plugin ids that cannot be compared because neither the
            install nor the marketplace declares a version.
        errors: Per-marketplace or per-plugin failures, already redacted.
    """

    updated: tuple[PluginUpdate, ...] = ()
    available: tuple[PluginUpdate, ...] = ()
    newly_available: tuple[PluginUpdate, ...] = ()
    unversioned: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def split_plugin_id(plugin_id: str) -> tuple[str, str]:
    """Split a plugin id in `{plugin}@{marketplace}` form.

    Returns:
        Plugin and marketplace names.

    Raises:
        ValueError: If either part is missing.
    """
    if "@" not in plugin_id:
        msg = f"Invalid plugin id {plugin_id!r}; expected name@marketplace"
        raise ValueError(msg)
    plugin, marketplace = plugin_id.rsplit("@", 1)
    if not plugin or not marketplace:
        msg = f"Invalid plugin id {plugin_id!r}; expected name@marketplace"
        raise ValueError(msg)
    return plugin, marketplace
