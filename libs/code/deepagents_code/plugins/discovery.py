"""Plugin discovery, install, and enablement helpers."""

from __future__ import annotations

import logging
import shutil
import threading
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from deepagents_code.plugins.manifest import (
    PluginManifestError,
    build_inventory,
    load_manifest,
)
from deepagents_code.plugins.marketplace import (
    MarketplaceError,
    load_marketplace,
    load_marketplace_location,
    materialize_marketplace_source,
    materialize_plugin_source,
    parse_marketplace_source,
    redact_urls_in_text,
    unresolved_source_message,
)
from deepagents_code.plugins.models import (
    BrokenPluginInstall,
    LocalMarketplaceSource,
    MarketplacePluginEntry,
    MarketplaceRecord,
    MarketplaceSource,
    PluginDiscoveryResult,
    PluginInstance,
    PluginManifest,
    PluginMarketplace,
    PluginUpdate,
    PluginUpdateResult,
    RepositoryMarketplaceSource,
    UrlMarketplaceSource,
    split_plugin_id,
)
from deepagents_code.plugins.store import (
    cache_and_register_plugin,
    ensure_marketplace_cache_dir,
    ensure_plugin_data_dir,
    get_primary_install_entry,
    install_path_exists,
    load_available_plugin_updates,
    load_enabled_plugin_ids,
    load_installed_plugins,
    load_marketplace_records,
    plugin_data_dir,
    plugin_mutation_lock,
    remove_marketplace_record,
    save_available_plugin_updates,
    save_marketplace_record,
    set_plugin_enabled,
    uninstall_plugin as uninstall_plugin_record,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence, Set as AbstractSet

logger = logging.getLogger(__name__)

_reported_broken: set[tuple[str, str]] = set()
"""Broken installs already shown to the user in this process."""

_reported_broken_lock = threading.Lock()


@plugin_mutation_lock()
def add_local_marketplace(path: str | Path) -> PluginMarketplace:
    """Add a local marketplace to dcode state.

    Args:
        path: Marketplace root directory.

    Returns:
        Parsed marketplace.
    """
    marketplace = load_marketplace(Path(path))
    save_marketplace_record(
        MarketplaceRecord(
            name=marketplace.name,
            source_type="directory",
            source=str(marketplace.root),
            install_location=str(marketplace.root),
        )
    )
    return marketplace


@plugin_mutation_lock()
def add_marketplace_source(raw: str) -> PluginMarketplace:
    """Add a marketplace from a pasted source string.

    Args:
        raw: GitHub shorthand, Git URL, marketplace JSON URL, file, or directory.

    Returns:
        Parsed marketplace.
    """
    source = parse_marketplace_source(raw)
    marketplace, location = materialize_marketplace_source(source)
    save_marketplace_record(
        MarketplaceRecord(
            name=marketplace.name,
            source_type=source.source_type,
            source=source.value,
            install_location=str(location),
            ref=source.ref if isinstance(source, RepositoryMarketplaceSource) else None,
        )
    )
    return marketplace


@plugin_mutation_lock()
def remove_marketplace(name: str) -> bool:
    """Remove a marketplace and every plugin installed from it.

    Local marketplace source directories are never deleted. Managed marketplace
    clones and installed plugin caches are removed.

    Args:
        name: Marketplace name.

    Returns:
        `True` when a configured marketplace was removed.
    """
    record = load_marketplace_records().get(name)
    if record is None:
        return False

    installed = load_installed_plugins(strict=True)
    enabled = load_enabled_plugin_ids(strict=True)
    plugin_ids = set(installed) | set(enabled)
    for plugin_id in plugin_ids:
        try:
            _plugin_name, marketplace_name = split_plugin_id(plugin_id)
        except ValueError:
            continue
        if marketplace_name == name:
            uninstall_plugin(plugin_id)

    removed = remove_marketplace_record(name)
    location = Path(record.install_location)
    try:
        resolved = location.resolve()
        cache_root = ensure_marketplace_cache_dir().resolve()
    except OSError:
        return removed
    if record.source_type in {"github", "git", "url"} and resolved.is_relative_to(
        cache_root
    ):
        if resolved.is_dir():
            shutil.rmtree(resolved, ignore_errors=True)
        elif resolved.is_file():
            resolved.unlink(missing_ok=True)
    return removed


def _require_installed_plugin(plugin_id: str) -> None:
    """Raise when `plugin_id` does not identify an installed plugin.

    Raises:
        MarketplaceError: If the plugin is not installed.
    """
    if plugin_id not in load_installed_plugins(strict=True):
        msg = f"Plugin {plugin_id!r} is not installed"
        raise MarketplaceError(msg)


@plugin_mutation_lock()
def set_installed_plugin_enabled(plugin_id: str, *, enabled: bool) -> None:
    """Set the enabled state of an installed plugin.

    Args:
        plugin_id: Plugin id in `{name}@{marketplace}` form.
        enabled: Whether to enable the plugin.
    """
    _require_installed_plugin(plugin_id)
    set_plugin_enabled(plugin_id, enabled)
    if enabled:
        ensure_plugin_data_dir(plugin_id)


@plugin_mutation_lock()
def uninstall_plugin(plugin_id: str) -> None:
    """Uninstall a plugin (disable, clear records, delete orphaned cache).

    Args:
        plugin_id: Plugin id in `{name}@{marketplace}` form.
    """
    uninstall_plugin_record(plugin_id)


def _remote_marketplace_source(record: MarketplaceRecord) -> MarketplaceSource | None:
    """Rebuild the remote source for a persisted marketplace record.

    Returns:
        The repository or URL source, or `None` for local marketplaces.
    """
    match record.source_type:
        case "github" | "git":
            return RepositoryMarketplaceSource(
                source_type=record.source_type, value=record.source, ref=record.ref
            )
        case "url":
            return UrlMarketplaceSource(source_type="url", value=record.source)
        case _:
            return None


def load_record_marketplace(
    record: MarketplaceRecord, *, refresh_missing: bool = False
) -> PluginMarketplace:
    """Load a cached catalog, fetching the default on first browse.

    Returns:
        Parsed marketplace.

    Raises:
        MarketplaceError: If fetching is blocked by offline mode or a plugin mutation.
    """
    location = Path(record.install_location)
    refresh_missing = refresh_missing or (
        record.name == "langchain-plugins"
        and record.source_type == "github"
        and record.source == "langchain-ai/langchain-plugins"
    )
    source = _remote_marketplace_source(record) if refresh_missing else None
    if source is not None and not location.exists():
        from deepagents_code._env_vars import OFFLINE, is_env_truthy

        if is_env_truthy(OFFLINE):
            msg = f"Marketplace {record.name!r} is not cached; connect to browse it"
            raise MarketplaceError(msg)
        from filelock import Timeout

        try:
            with plugin_mutation_lock(timeout=0):
                if location.exists():
                    return load_marketplace_location(location)
                marketplace, location = materialize_marketplace_source(source)
                save_marketplace_record(replace(record, install_location=str(location)))
                return marketplace
        except Timeout as exc:
            msg = (
                "Another plugin operation is in progress; "
                "retry browsing when it finishes"
            )
            raise MarketplaceError(msg) from exc
    return load_marketplace_location(location)


def _resolve_marketplace_and_entry(
    plugin_id: str,
    *,
    refresh_missing: bool = False,
) -> tuple[PluginMarketplace, MarketplacePluginEntry]:
    try:
        plugin_name, marketplace_name = split_plugin_id(plugin_id)
    except ValueError as exc:
        raise MarketplaceError(str(exc)) from exc
    records = load_marketplace_records()
    record = records.get(marketplace_name)
    if record is None:
        msg = f"Marketplace {marketplace_name!r} is not configured"
        raise MarketplaceError(msg)
    marketplace = load_record_marketplace(record, refresh_missing=refresh_missing)
    entry = next(
        (plugin for plugin in marketplace.plugins if plugin.name == plugin_name),
        None,
    )
    if entry is None:
        msg = f"Plugin {plugin_id!r} not found in marketplace {marketplace_name}"
        raise MarketplaceError(msg)
    return marketplace, entry


@plugin_mutation_lock()
def install_plugin(plugin_id: str) -> PluginInstance:
    """Install a marketplace plugin into the versioned cache and enable it.

    Copies the plugin source into `plugins/cache/{marketplace}/{plugin}/{version}/`,
    writes `installed_plugins.json`, and enables the plugin.

    Args:
        plugin_id: Plugin id in `{name}@{marketplace}` form.

    Returns:
        Discovered plugin instance loaded from the cache path.

    Raises:
        MarketplaceError: If the marketplace/plugin cannot be resolved, the
            source is unsupported, or the cached plugin fails to load.
    """
    installed = load_installed_plugins(strict=True)
    load_enabled_plugin_ids(strict=True)
    marketplace, entry = _resolve_marketplace_and_entry(plugin_id)
    existing = installed.get(plugin_id)
    cache_path = _copy_plugin_to_cache(
        plugin_id,
        marketplace,
        entry,
        refresh=existing is not None and not install_path_exists(existing.install_path),
    )

    set_plugin_enabled(plugin_id, True)
    ensure_plugin_data_dir(plugin_id)

    instance, warnings = _plugin_from_install_path(
        plugin_id=plugin_id,
        root=cache_path,
        marketplace_name=marketplace.name,
        fallback_name=entry.name,
    )
    if instance is None:
        detail = "; ".join(warnings)
        uninstall_plugin_record(plugin_id)
        msg = f"Installed {plugin_id} but failed to load from cache: {detail}"
        raise MarketplaceError(msg)
    return instance


@plugin_mutation_lock()
def reinstall_plugin(plugin_id: str) -> PluginInstance:
    """Restore an installed plugin's files from its marketplace source.

    Unlike `install_plugin`, this always replaces the cached copy, even when the
    registry already lists the same version, so it repairs missing or damaged
    files. The enabled state and the plugin's data directory are left as-is.

    Args:
        plugin_id: Plugin id in `{name}@{marketplace}` form.

    Returns:
        Plugin instance loaded from the refreshed cache path.

    Raises:
        MarketplaceError: If the plugin is not installed, its source cannot be
            resolved, or the refreshed copy fails to load.
    """
    _require_installed_plugin(plugin_id)
    load_enabled_plugin_ids(strict=True)
    marketplace, entry = _resolve_marketplace_and_entry(plugin_id, refresh_missing=True)
    cache_path = _copy_plugin_to_cache(plugin_id, marketplace, entry, refresh=True)
    instance, warnings = _plugin_from_install_path(
        plugin_id=plugin_id,
        root=cache_path,
        marketplace_name=marketplace.name,
        fallback_name=entry.name,
    )
    if instance is None:
        msg = f"Reinstalled {plugin_id} but failed to load it: {'; '.join(warnings)}"
        raise MarketplaceError(msg)
    with _reported_broken_lock:
        _reported_broken.difference_update(
            key for key in tuple(_reported_broken) if key[0] == plugin_id
        )
    return instance


def _copy_plugin_to_cache(
    plugin_id: str,
    marketplace: PluginMarketplace,
    entry: MarketplacePluginEntry,
    *,
    refresh: bool,
) -> Path:
    """Materialize a plugin source, copy it into the cache, and register it.

    Returns:
        Absolute path to the cached plugin root.

    Raises:
        MarketplaceError: If the source cannot be resolved or its manifest is
            invalid.
    """
    rejections: list[str] = []
    source_root = materialize_plugin_source(marketplace, entry, rejections=rejections)
    if source_root is None:
        raise MarketplaceError(unresolved_source_message(plugin_id, entry, rejections))
    try:
        manifest, _manifest_path, manifest_warnings = load_manifest(
            source_root, fallback_name=entry.name
        )
    except PluginManifestError as exc:
        msg = f"Cannot install {plugin_id}: {exc}"
        raise MarketplaceError(msg) from exc
    for warning in manifest_warnings:
        logger.debug("Plugin install warning for %s: %s", plugin_id, warning)
    return cache_and_register_plugin(
        plugin_id,
        source_root,
        version=manifest.version if manifest is not None else None,
        validate=partial(
            _validate_plugin_copy, plugin_id=plugin_id, fallback_name=entry.name
        ),
        refresh=refresh,
    )


def _validate_plugin_copy(
    root: Path,
    *,
    plugin_id: str,
    fallback_name: str,
) -> None:
    try:
        manifest, _manifest_path, warnings = load_manifest(
            root, fallback_name=fallback_name
        )
    except PluginManifestError as exc:
        msg = f"Cannot install {plugin_id}: {exc}"
        raise MarketplaceError(msg) from exc
    build_inventory(root, manifest, warnings)


def _plugin_from_install_path(
    *,
    plugin_id: str,
    root: Path,
    marketplace_name: str,
    fallback_name: str,
) -> tuple[PluginInstance | None, tuple[str, ...]]:
    warnings: list[str] = []
    try:
        manifest, _manifest_path, manifest_warnings = load_manifest(
            root, fallback_name=fallback_name
        )
    except PluginManifestError as exc:
        return None, (f"Skipping plugin {plugin_id}: {exc}",)
    warnings.extend(manifest_warnings)
    name = manifest.name if manifest and manifest.name else fallback_name
    inventory = build_inventory(root, manifest, tuple(warnings))
    try:
        instance = PluginInstance(
            plugin_id=plugin_id,
            name=name,
            marketplace=marketplace_name,
            version=manifest.version if manifest is not None else None,
            root=root,
            data_dir=plugin_data_dir(plugin_id),
            manifest=manifest,
            inventory=inventory,
        )
    except ValueError as exc:
        return None, (f"Skipping plugin {plugin_id}: {exc}",)
    return instance, inventory.warnings


def plugin_auto_update_setting() -> tuple[bool, str]:
    """Resolve whether plugin auto-updates are enabled and from which source.

    Returns:
        The enabled state and its configuration source.
    """
    from deepagents_code.config_manifest import (
        _emit_ranked_diagnostics,
        _ranked_source,
        get_option,
    )
    from deepagents_code.configuration.resolver import get_config_resolver

    option = get_option("plugins.auto_update")
    if option is None:
        return True, "default"
    resolved = get_config_resolver().get(option)
    _emit_ranked_diagnostics(option, resolved)
    return bool(resolved.value), _ranked_source(resolved)


@dataclass(frozen=True, slots=True, kw_only=True)
class _PendingUpdate:
    plugin_id: str
    entry: MarketplacePluginEntry
    source_root: Path
    manifest: PluginManifest
    update: PluginUpdate


def _refresh_source(
    record: MarketplaceRecord, *, include_local: bool
) -> MarketplaceSource | None:
    match record.source_type:
        case "directory" | "file" if include_local:
            return LocalMarketplaceSource(
                source_type=record.source_type, value=record.source
            )
        case _:
            return _remote_marketplace_source(record)


def _refresh_marketplace(
    record: MarketplaceRecord, *, include_local: bool, errors: list[str]
) -> PluginMarketplace | None:
    source = _refresh_source(record, include_local=include_local)
    if source is None:
        return None
    try:
        marketplace, _ = materialize_marketplace_source(source)
        if marketplace.name != record.name:
            msg = (
                f"Marketplace {record.name!r} now declares the name "
                f"{marketplace.name!r}"
            )
            raise MarketplaceError(msg)
    except (OSError, RuntimeError, ValueError) as exc:
        detail = redact_urls_in_text(str(exc))
        logger.warning(
            "Could not refresh plugin marketplace %s: %s", record.name, detail
        )
        errors.append(f"Could not refresh marketplace {record.name}: {detail}")
        return None
    return marketplace


def _pending_update(
    marketplace: PluginMarketplace, plugin_id: str, installed_version: str | None
) -> _PendingUpdate | None:
    plugin_name, _ = split_plugin_id(plugin_id)
    entry = next((p for p in marketplace.plugins if p.name == plugin_name), None)
    if entry is None:
        msg = f"Plugin {plugin_id!r} not found in marketplace {marketplace.name}"
        raise MarketplaceError(msg)
    rejections: list[str] = []
    source_root = materialize_plugin_source(marketplace, entry, rejections=rejections)
    if source_root is None:
        raise MarketplaceError(unresolved_source_message(plugin_id, entry, rejections))
    manifest, _manifest_path, _warnings = load_manifest(
        source_root, fallback_name=entry.name
    )
    if (
        manifest is None
        or manifest.name != plugin_name
        or not manifest.version
        or manifest.version == installed_version
    ):
        return None
    update = PluginUpdate(
        plugin_id=plugin_id,
        installed_version=installed_version,
        available_version=manifest.version,
    )
    return _PendingUpdate(
        plugin_id=plugin_id,
        entry=entry,
        source_root=source_root,
        manifest=manifest,
        update=update,
    )


def _install_update(pending: _PendingUpdate) -> None:
    cache_and_register_plugin(
        pending.plugin_id,
        pending.source_root,
        version=pending.update.available_version,
        validate=partial(
            _validate_plugin_copy,
            plugin_id=pending.plugin_id,
            fallback_name=pending.entry.name,
        ),
    )


def _collect_updates(
    targets: AbstractSet[str],
    *,
    include_local: bool,
    refresh_all: bool,
    should_install: Callable[[PluginManifest], bool],
) -> tuple[PluginUpdateResult, frozenset[str]]:
    """Compare installed target plugins with their marketplaces.

    Returns:
        Installed and available updates plus redacted per-source errors, and the
        plugin ids whose comparison completed.
    """
    records = load_marketplace_records(strict=True)
    installed = load_installed_plugins(strict=True)
    updated: list[PluginUpdate] = []
    available: list[PluginUpdate] = []
    unversioned: list[str] = []
    errors: list[str] = []
    checked: set[str] = set()
    for name, record in sorted(records.items()):
        plugin_ids = [
            plugin_id
            for plugin_id in sorted(targets)
            if plugin_id.rpartition("@")[2] == name and plugin_id in installed
        ]
        if not plugin_ids and (
            not refresh_all
            or (
                record.name == "langchain-plugins"
                and not Path(record.install_location).exists()
            )
        ):
            continue
        marketplace = _refresh_marketplace(
            record, include_local=include_local, errors=errors
        )
        if marketplace is None:
            continue
        for plugin_id in plugin_ids:
            installed_version = installed[plugin_id].version
            try:
                pending = _pending_update(marketplace, plugin_id, installed_version)
                checked.add(plugin_id)
                if pending is None:
                    if installed_version is None:
                        unversioned.append(plugin_id)
                    continue
                if not should_install(pending.manifest):
                    available.append(pending.update)
                    continue
                _install_update(pending)
                updated.append(pending.update)
            except (OSError, RuntimeError, ValueError) as exc:
                detail = redact_urls_in_text(str(exc))
                logger.warning("Could not update plugin %s: %s", plugin_id, detail)
                errors.append(f"Could not update plugin {plugin_id}: {detail}")
    result = PluginUpdateResult(
        updated=tuple(updated),
        available=tuple(available),
        unversioned=tuple(unversioned),
        errors=tuple(errors),
    )
    return result, frozenset(checked)


def _record_available_updates(
    result: PluginUpdateResult, checked: AbstractSet[str]
) -> PluginUpdateResult:
    """Persist available updates and mark those no earlier check reported.

    Entries for plugins this check could not compare, such as after a failed
    marketplace refresh, are kept so they are not announced again later.

    Returns:
        `result` with `newly_available` filled in.
    """
    previous = load_available_plugin_updates()
    current = {
        plugin_id: version
        for plugin_id, version in previous.items()
        if plugin_id not in checked
    }
    current.update((u.plugin_id, u.available_version) for u in result.available)
    if current != previous:
        try:
            save_available_plugin_updates(current)
        except OSError:
            logger.warning("Could not save available plugin updates", exc_info=True)
    newly = tuple(
        u for u in result.available if previous.get(u.plugin_id) != u.available_version
    )
    return replace(result, newly_available=newly)


def available_updates_message(updates: Sequence[PluginUpdate]) -> str:
    """Build the notification announcing plugin updates that were not installed.

    Returns:
        One-line message pointing the user at `/plugins`.
    """
    from deepagents_code.config import get_glyphs

    if len(updates) == 1:
        update = updates[0]
        name = update.plugin_id.rsplit("@", 1)[0]
        arrow = get_glyphs().arrow_right
        return (
            f"Plugin update available: {name} {update.installed_label} {arrow} "
            f"{update.available_version}. Open /plugins to update."
        )
    return f"Updates available for {len(updates)} plugins. Open /plugins to update."


def unversioned_plugin_message(plugin_id: str) -> str:
    """Explain why an unversioned plugin cannot be checked for updates.

    Returns:
        One-line message pointing the user at `dcode plugin reinstall`.
    """
    return (
        f"{plugin_id} is unversioned; can't check for updates. "
        f"Run `dcode plugin reinstall {plugin_id}` to refresh it."
    )


def check_plugin_updates() -> PluginUpdateResult:
    """Refresh remote marketplaces and update enabled, opted-in plugins.

    Plugins whose manifest opts into `autoUpdate` are installed; other plugins
    with a different marketplace version are reported as available.

    Returns:
        Update outcome; empty when offline, disabled, or another mutation is
        in progress.
    """
    from filelock import Timeout

    from deepagents_code._env_vars import OFFLINE, is_env_truthy

    if is_env_truthy(OFFLINE) or not plugin_auto_update_setting()[0]:
        return PluginUpdateResult()
    try:
        with plugin_mutation_lock(timeout=0):
            result, checked = _collect_updates(
                load_enabled_plugin_ids(strict=True),
                include_local=False,
                refresh_all=True,
                should_install=lambda manifest: manifest.auto_update,
            )
            return _record_available_updates(result, checked)
    except Timeout:
        logger.debug(
            "Skipping plugin update check because another mutation holds the lock"
        )
        return PluginUpdateResult()


@plugin_mutation_lock()
def update_plugins(
    plugin_ids: Collection[str] = (), *, check_only: bool = False
) -> PluginUpdateResult:
    """Update installed plugins to their marketplace versions.

    Args:
        plugin_ids: Plugins to update; every installed plugin when empty.
        check_only: Report available updates without installing them.

    Returns:
        Update outcome.

    Raises:
        MarketplaceError: If a requested plugin is not installed.
    """
    installed = load_installed_plugins(strict=True)
    targets = frozenset(plugin_ids) or frozenset(installed)
    missing = sorted(targets - installed.keys())
    if missing:
        msg = f"Plugin {missing[0]!r} is not installed"
        raise MarketplaceError(msg)
    result, _checked = _collect_updates(
        targets,
        include_local=True,
        refresh_all=False,
        should_install=lambda _manifest: not check_only,
    )
    if result.updated:
        remaining = load_available_plugin_updates()
        for update in result.updated:
            remaining.pop(update.plugin_id, None)
        save_available_plugin_updates(remaining)
    return result


def discover_plugins() -> PluginDiscoveryResult:
    """Discover enabled marketplace plugins from their install cache paths.

    Returns:
        Discovery result. Broken marketplaces/plugins are returned as warnings and
        never abort sibling plugin loading.
    """
    enabled = load_enabled_plugin_ids()
    plugins: list[PluginInstance] = []
    warnings: list[str] = []
    broken: list[BrokenPluginInstall] = []

    for plugin_id in sorted(enabled):
        try:
            plugin_name, marketplace_name = split_plugin_id(plugin_id)
        except ValueError:
            warnings.append(f"Ignoring invalid plugin id {plugin_id!r}")
            continue
        entry = get_primary_install_entry(plugin_id)
        if entry is None:
            warnings.append(
                f"Plugin {plugin_id} is enabled but not installed "
                "(missing installed_plugins.json entry); run install to fix this"
            )
            continue
        root = Path(entry.install_path)
        try:
            root_exists = root.is_dir()
        except (OSError, RuntimeError) as exc:
            warnings.append(f"Plugin {plugin_id} cache could not be inspected: {exc}")
            continue
        if not root_exists:
            logger.debug(
                "Plugin %s is enabled but its install path %s is not a directory",
                plugin_id,
                entry.install_path,
            )
            broken.append(
                BrokenPluginInstall(
                    plugin_id=plugin_id, install_path=entry.install_path
                )
            )
            continue
        try:
            plugin, plugin_warnings = _plugin_from_install_path(
                plugin_id=plugin_id,
                root=root,
                marketplace_name=marketplace_name,
                fallback_name=plugin_name,
            )
        except (OSError, RuntimeError) as exc:
            warnings.append(f"Skipping plugin {plugin_id}: {exc}")
            continue
        warnings.extend(plugin_warnings)
        if plugin is not None:
            plugins.append(plugin)

    return PluginDiscoveryResult(
        plugins=tuple(plugins), warnings=tuple(warnings), broken=tuple(broken)
    )


def claim_broken_install_notices(
    broken: tuple[BrokenPluginInstall, ...],
) -> tuple[BrokenPluginInstall, ...]:
    """Return broken installs that have not yet been shown in this process.

    Several consumers (skills, hooks, MCP, the plugin manager) run discovery
    independently. Routing user-facing notices through this claim keeps each
    broken install to one warning per process while leaving other discovery
    warnings untouched. A successful `reinstall_plugin` releases the claim.

    Args:
        broken: Broken installs from a discovery result.

    Returns:
        The subset not previously claimed, in input order.
    """
    with _reported_broken_lock:
        fresh = tuple(
            item
            for item in broken
            if (item.plugin_id, item.install_path) not in _reported_broken
        )
        _reported_broken.update((item.plugin_id, item.install_path) for item in fresh)
    return fresh


def list_available_plugins() -> tuple[tuple[str, str, bool], ...]:
    """List plugins from configured marketplaces.

    Returns:
        Tuples of `(plugin_id, description, enabled)`.
    """
    records = load_marketplace_records()
    enabled = load_enabled_plugin_ids()
    rows: list[tuple[str, str, bool]] = []
    for name, record in sorted(records.items()):
        try:
            marketplace = load_record_marketplace(record)
        except MarketplaceError as exc:
            rows.append((f"<marketplace:{name}>", str(exc), False))
            continue
        for plugin in marketplace.plugins:
            plugin_id = f"{plugin.name}@{marketplace.name}"
            rows.append((plugin_id, plugin.description or "", plugin_id in enabled))
    return tuple(rows)


def list_installed_plugin_ids() -> frozenset[str]:
    """Return plugin ids that have install records.

    Returns:
        Set of installed plugin ids.
    """
    return frozenset(load_installed_plugins())
