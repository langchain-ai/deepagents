"""Shared fixtures for unit tests."""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import pytest

from unit_tests._sharding import (
    UNIT_TESTS_DIR,
    ShardPlan,
    discover_test_files,
    load_weights,
    parse_shard,
    plan_shards,
)

# Select a synthetic launch profile before pytest imports any test module (and
# therefore before any `deepagents_code` module can freeze `PATHS`). Function-
# scoped fixtures are too late for this launch-time setting. Keep the temporary
# directory alive for the worker process; its contents are synthetic fixtures,
# never the developer's real profile or dotenv files.
_TEST_PROFILE_HOME = tempfile.TemporaryDirectory(prefix="deepagents-code-tests-")
os.environ["DEEPAGENTS_HOME"] = _TEST_PROFILE_HOME.name

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Generator, Iterator, Mapping
    from unittest.mock import MagicMock

    from textual.css.model import RuleSet
    from textual.css.types import CSSLocation
    from textual.pilot import Pilot
    from textual.screen import Screen

    from deepagents_code._paths import DeepAgentsPathSnapshot
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.config_manifest import ConfigOption


class DrainModalCommands(Protocol):
    """Await the detached slash-command continuations on an app."""

    def __call__(self, app: DeepAgentsApp) -> Coroutine[Any, Any, None]:
        """Await every in-flight continuation, re-raising the first failure."""
        ...


class WaitForModal(Protocol):
    """Pump an app until a modal screen appears or goes away."""

    def __call__(
        self,
        pilot: Pilot[None],
        screen_type: type[Screen[Any]],
        *,
        present: bool,
        wait_seconds: float = ...,
    ) -> Coroutine[Any, Any, None]:
        """Wait for `screen_type` to match `present`, asserting on timeout."""
        ...


_UPDATE_CHECK_SELF_MANAGED_MARK = "self_managed_update_check"


@pytest.fixture
def btw_app(monkeypatch: pytest.MonkeyPatch) -> tuple[DeepAgentsApp, MagicMock]:
    """Build an app with an existing conversation and an isolated side-answer client."""
    from unittest.mock import AsyncMock, MagicMock

    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.remote_client import RemoteAgent

    app = DeepAgentsApp(agent=MagicMock(), thread_id="btw-test")
    monkeypatch.setattr(app, "_post_paint_init", AsyncMock())
    monkeypatch.setattr(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value={"messages": [{"type": "human", "content": "main"}]}),
    )
    remote = MagicMock(spec=RemoteAgent)
    remote.abtw.return_value = "Side answer"
    remote.get_cached_session_cost.return_value = None
    monkeypatch.setattr(app, "_remote_agent", lambda: remote)
    return app, remote


@pytest.fixture
def posix_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build and run uv commands the way dcode does on POSIX hosts.

    On Windows, dcode double-quotes uv arguments for cmd.exe and defers every
    install to the user's shell. Tests that assert the `shlex.quote`-d command
    or drive an install through the subprocess pin the host here, so they pass
    on Windows too.
    """
    from deepagents_code import update_check

    monkeypatch.setattr(update_check, "_is_windows", lambda: False)


@pytest.fixture
def no_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force paste-back OAuth before login binds a loopback socket."""
    import webbrowser
    from unittest.mock import Mock

    monkeypatch.setattr(webbrowser, "get", Mock(side_effect=webbrowser.Error))


@pytest.fixture
def screen_layouts(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Record every screen layout pass, one entry per pass.

    A layout pass arranges the whole widget tree, so its count is what a test
    bounds when it asserts that an update stays cheap. Clear the list after
    setup to count from a known point.
    """
    from textual.screen import Screen

    passes: list[None] = []
    refresh_layout = Screen._refresh_layout

    def counted(self: Screen, *args: object, **kwargs: object) -> None:
        passes.append(None)
        refresh_layout(self, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(Screen, "_refresh_layout", counted)
    return passes


def _self_manages_update_check(request: pytest.FixtureRequest) -> bool:
    """Return whether the test owns app-startup update-check setup."""
    return request.node.get_closest_marker(_UPDATE_CHECK_SELF_MANAGED_MARK) is not None


@pytest.fixture(autouse=True, scope="session")
def _warm_model_caches() -> Generator[None]:
    """Pre-populate model-config caches once per xdist worker.

    Tests like the model-selector UI tests call `get_available_models()` and
    `get_model_profiles()` during widget init.  Without a warm cache the first
    invocation in each worker process pays ~800-1200 ms of disk I/O to discover
    provider profiles via `importlib.util`.  Paying that cost once per session
    instead of once per test shaves significant time off the overall run.

    Keep Ollama discovery disabled so ordinary UI tests do not probe a local
    daemon. Tests that cover discovery delete the override before calling it.

    Tests that explicitly need a clean cache (e.g. `test_model_config.py`) use
    their own function-scoped `clear_caches()` fixture which overrides this.
    """
    discovery_var = "DEEPAGENTS_CODE_OLLAMA_DISCOVERY"
    original = os.environ.get(discovery_var)
    os.environ[discovery_var] = "0"
    try:
        with contextlib.suppress(Exception):
            from deepagents_code.model_config import (
                get_available_models,
                get_model_profiles,
            )

            get_available_models()
            get_model_profiles()
        yield
    finally:
        if original is None:
            os.environ.pop(discovery_var, None)
        else:
            os.environ[discovery_var] = original


@pytest.fixture(autouse=True, scope="session")
def _share_css_parse_cache() -> Generator[None]:
    """Share parsed Textual CSS across every `App` a worker boots.

    Textual caches parsed rules per `Stylesheet`, so each `run_test()` re-parses
    the app's CSS from scratch; across ~1,600 app boots that was ~18% of suite
    wall time. Keying on the stylesheet variables keeps theme changes correct.
    """
    from textual.css.stylesheet import Stylesheet

    original = Stylesheet._parse_rules
    cache: dict[tuple[object, ...], list[RuleSet]] = {}

    def _parse_rules(
        self: Stylesheet,
        css: str,
        read_from: CSSLocation,
        is_default_rules: bool = False,
        tie_breaker: int = 0,
        scope: str = "",
    ) -> list[RuleSet]:
        variables = tuple(sorted(self._variables.items()))
        key = (css, read_from, is_default_rules, tie_breaker, scope, variables)
        if key not in cache:
            cache[key] = original(
                self, css, read_from, is_default_rules, tie_breaker, scope
            )
        return cache[key]

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(Stylesheet, "_parse_rules", _parse_rules)
        yield


@pytest.fixture(autouse=True)
def _restore_os_environ() -> Generator[None]:
    """Snapshot and restore `os.environ` around every test.

    Production code under test (`_ensure_bootstrap`, `_load_dotenv`,
    `_apply_default_langsmith_project`) writes to `os.environ` directly. When a
    test clears a variable with `monkeypatch.delenv(name, raising=False)` that
    was already absent, monkeypatch records no undo entry — so a later direct
    write by that code survives teardown and leaks into subsequent tests (e.g.
    a dotenv-reload test leaking `DEEPAGENTS_CODE_OPENAI_API_KEY` into a gateway
    key-mismatch test). Defined before the other autouse fixtures so it tears
    down last, leaving `os.environ` pristine no matter how a key was set.

    Restores by diffing against the snapshot rather than a blanket
    `clear()`/`update()`, so a test that never touches `os.environ` (the vast
    majority) triggers zero `putenv` calls on teardown.
    """
    snapshot = dict(os.environ)
    try:
        yield
    finally:
        for key in [key for key in os.environ if key not in snapshot]:
            del os.environ[key]
        for key, value in snapshot.items():
            if os.environ.get(key) != value:
                os.environ[key] = value


@pytest.fixture(autouse=True)
def _restore_dotenv_loader_state() -> Generator[None]:
    """Snapshot and restore the dotenv loader's module-level maps.

    `_load_dotenv` records every value it injects in two module dicts
    (`_dotenv_loaded_values` and its `_dotenv_provenance` sibling) so a later
    reload can strip them and `dcode config` can name the file behind an
    `env (...)` source. Tests that call the loader leave entries behind, and the
    hand-rolled `try/finally ... _dotenv_loaded_values.clear()` idiom several of
    them use clears only the first map, leaking `tmp_path` paths that no longer
    exist into later tests. Restoring both here removes the need for callers to
    know how many maps the loader keeps.

    Reads the module attributes on teardown rather than holding the dicts, so a
    test that swaps one out with `monkeypatch.setattr` (whose teardown runs
    first) still gets the real map restored.
    """
    import deepagents_code.config as config_mod

    loaded = dict(config_mod._dotenv_loaded_values)
    provenance = dict(config_mod._dotenv_provenance)
    try:
        yield
    finally:
        config_mod._dotenv_loaded_values.clear()
        config_mod._dotenv_loaded_values.update(loaded)
        config_mod._dotenv_provenance.clear()
        config_mod._dotenv_provenance.update(provenance)


@pytest.fixture(autouse=True)
def _clear_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent LangSmith env vars loaded from .env from leaking into tests.

    `deepagents_code.config` loads dotenv lazily on first `credentials` access
    (via `_ensure_bootstrap()` / `_load_dotenv()`, which reads values with
    `dotenv.dotenv_values()`) and may inject `LANGSMITH_*` variables from a
    local `.env` file. Because those mutations persist in `os.environ`, they
    can be present before this fixture runs, causing spurious failures in unit
    tests that run with `--disable-socket` because the LangSmith client
    attempts real HTTP requests.

    Each test that *needs* LangSmith variables should set them explicitly via
    `monkeypatch.setenv` or `patch.dict("os.environ", ...)`.

    The launch snapshot is reset to "all unset" too. Pytest collection can
    bootstrap `credentials` before this fixture runs, which captures the
    developer's shell LangSmith exports. A reload then restores those exports
    over the values a test sets, so a test can pass in CI and fail locally.

    The user snapshot gets the same reset. Before bootstrap runs it is empty,
    which the server-launch encoder rejects, so tests that spawn the server
    would otherwise depend on whether an earlier test bootstrapped config.

    The deferred-redaction flags and orphaned-tracing notice are reset as well.
    A test that runs `cli_main` down the TUI path sets the flags, and a later
    `create_model` would then install the redacting client under that test's
    patched config; a test that triggers `_disable_orphaned_tracing` without
    draining the notice would otherwise toast it in the next app test.
    """
    import deepagents_code.config as config_mod

    monkeypatch.setattr(config_mod, "_reconciled_tracing_values", {})
    monkeypatch.setattr(config_mod, "_orphaned_tracing_disabled_notice", None)
    monkeypatch.setattr(config_mod._bootstrap_state, "defer_redaction", False)
    monkeypatch.setattr(config_mod._bootstrap_state, "redaction_pending", False)
    monkeypatch.setattr(
        config_mod._bootstrap_state,
        "launch_langsmith_env",
        config_mod._langsmith_selectors_from({}),
    )
    monkeypatch.setattr(
        config_mod._bootstrap_state,
        "user_langsmith_env",
        config_mod._langsmith_selectors_from({}),
    )
    for key in (
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_ENDPOINT",
        "LANGCHAIN_ENDPOINT",
        "LANGSMITH_PROJECT",
        "DEEPAGENTS_CODE_LANGSMITH_PROJECT",
        "DEEPAGENTS_CODE_LANGSMITH_REDACT",
        "DEEPAGENTS_CODE_LANGSMITH_API_KEY",
        "DEEPAGENTS_CODE_LANGCHAIN_API_KEY",
        "DEEPAGENTS_CODE_LANGSMITH_TRACING",
        "DEEPAGENTS_CODE_LANGCHAIN_TRACING_V2",
    ):
        monkeypatch.delenv(key, raising=False)
    # langsmith caches env lookups (`get_env_var` is an `lru_cache`), so a
    # test that turned tracing on would keep it on for every later test in
    # the worker even after its env is restored. With tracing on, later agent
    # tests attach a LangChainTracer whose posts fail under --disable-socket.
    from langsmith import utils as langsmith_utils

    langsmith_utils.get_env_var.cache_clear()


@pytest.fixture(autouse=True)
def _disable_langsmith_batching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent test-created LangSmith clients from starting ingestion threads."""
    from langsmith import Client

    original_init = cast("Callable[..., None]", Client.__init__)

    def _init(self: Client, *args: object, **kwargs: object) -> None:
        kwargs["auto_batch_tracing"] = False
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(Client, "__init__", _init)


@pytest.fixture(autouse=True)
def _reset_langsmith_runtime_overrides() -> Iterator[None]:
    """Remove any process-global LangSmith runtime override a test installed.

    Server-graph startup installs one (see `deepagents_code._langsmith_runtime`).
    Without a reset it leaks into every later test in the worker.
    """
    yield
    from langsmith import set_runtime_overrides

    set_runtime_overrides()


@pytest.fixture(autouse=True)
def _fresh_runtime_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own process-global `runtime_state`.

    Creating a model (e.g. via `server_graph._make_graphs`) records it in
    `runtime_state`. Without a reset, a later test in the same worker inherits
    that model and, for instance, Auto mode tries to resolve its reviewer.
    """
    from deepagents_code import config

    monkeypatch.setattr(config, "_runtime_state_instance", config.RuntimeState())


@pytest.fixture(autouse=True)
def _clear_tavily_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent a Tavily key loaded from .env from leaking into tests.

    Like `LANGSMITH_*`, the lazy dotenv load on first `credentials` access (see
    `_clear_langsmith_env`) may inject `TAVILY_API_KEY` from a developer's
    local `.env`.
    A leaked key flips `credentials.has_tavily` to `True`, which silently changes
    onboarding behavior: the launch sequence short-circuits the Tavily step on
    a dev machine but runs it on CI, so a test that reaches the step passes
    locally yet hangs (real screen push) or writes a credential on CI.

    Each test that *needs* a Tavily key should set it explicitly via
    `monkeypatch.setenv` or patch `credentials.has_tavily`.
    """
    for key in ("TAVILY_API_KEY", "DEEPAGENTS_CODE_TAVILY_API_KEY"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _clear_project_mcp_trust_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent developer MCP trust decisions from changing unit-test behavior.

    These may already be present in `os.environ` before any fixture runs:
    `deepagents_code.config` loads dotenv lazily on first `credentials` access
    (via `_ensure_bootstrap()` / `_load_dotenv()`) and injects them from the
    developer's global `~/.deepagents/.env`. The dangerous allowlist adds
    project-agnostic trust decisions, so leaving it set changes trust-list and
    selective-project-trust assertions.
    Removing them here (rather than relying on each test) keeps the MCP,
    model-config, and main suites hermetic. `_isolate_global_dotenv` below
    prevents a later dotenv reread (e.g. via `/reload`) from restoring them.
    """
    for key in (
        "DEEPAGENTS_CODE_DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS",
        "DEEPAGENTS_CODE_DISABLED_PROJECT_MCP_SERVERS",
        "DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _isolate_user_hooks_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent the developer's real hook config from reaching hook loading.

    `_isolate_price_overrides` already redirects
    `model_config.DEFAULT_CONFIG_DIR`, but `hooks.loading` and `hooks.runtime`
    bind that name with a `from` import at module import. Whether they see the
    redirect is therefore an ordering accident: imported lazily inside a test
    they pick up `tmp_path`, but imported at collection -- which is what a
    whole-suite run does -- they keep the developer's real `~/.deepagents`.

    A `SessionEnd` entry there is the damaging case. Any `DeepAgentsApp` that
    finishes startup during a test loads it, and `App.exit()` consults
    `self._hooks.has_handlers(SESSION_END)` and takes the deferred-teardown
    branch when handlers exist, so `TestExitGracefulWorkerHandoff`'s
    synchronous-exit assertions fail. It reads as load-dependent flakiness
    because those tests race app startup, and it never reproduces in CI, where
    no such file exists.

    Rebind both to the same `tmp_path` the price-override fixture uses, so all
    three names agree on the user config directory, and drop the legacy
    loader's parse cache in case it already holds real entries. Tests needing
    hook config patch these explicitly, which still wins inside the test body.
    """
    for module in ("deepagents_code.hooks.loading", "deepagents_code.hooks.runtime"):
        monkeypatch.setattr(f"{module}.DEFAULT_CONFIG_DIR", tmp_path)

    import deepagents_code.hooks.legacy as hooks_legacy

    monkeypatch.setattr(hooks_legacy, "_hooks_config", None)


@pytest.fixture(autouse=True)
def _clear_debug_notifications_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent the debug-notifications override from changing suppression tests.

    `DEEPAGENTS_CODE_DEBUG_NOTIFICATIONS` may be loaded from the developer's
    global `~/.deepagents/.env` when `deepagents_code.config` loads dotenv
    lazily on first `credentials` access, before fixtures run. When set, the
    notification suppression path skips persistence -- it removes the entry
    without calling `suppress_warning` -- so tests asserting that a suppression
    is persisted (or that a failed suppression keeps the row) break. Tests that
    exercise the debug path set it explicitly.
    """
    monkeypatch.delenv("DEEPAGENTS_CODE_DEBUG_NOTIFICATIONS", raising=False)


@pytest.fixture(autouse=True)
def _clear_provider_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent provider base-URL env vars from leaking into tests.

    A developer machine provisioned with the LangSmith gateway exports
    `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL`, which `get_base_url` now reads as
    a fallback. Clear them (and the `DEEPAGENTS_CODE_` overrides) so base-URL
    tests are deterministic. Tests that need a value set it explicitly.
    """
    for key in (
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_URL",
        "BASETEN_BASE_URL",
        "BASETEN_API_BASE",
        "GOOGLE_GEMINI_BASE_URL",
        "DEEPAGENTS_CODE_OPENAI_BASE_URL",
        "DEEPAGENTS_CODE_ANTHROPIC_BASE_URL",
        "DEEPAGENTS_CODE_BASETEN_BASE_URL",
        "DEEPAGENTS_CODE_BASETEN_API_BASE",
        "DEEPAGENTS_CODE_GOOGLE_GEMINI_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _clear_onboarding_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local onboarding env overrides from affecting tests."""
    monkeypatch.delenv("DEEPAGENTS_CODE_ONBOARDING", raising=False)


@pytest.fixture(autouse=True)
def _clear_charset_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test with no charset override and no cached glyph set.

    A developer's `DEEPAGENTS_CODE_UI_CHARSET_MODE` outranks the unprefixed
    `UI_CHARSET_MODE` that tests set to pin a mode, and the detected mode is
    cached for the whole process.
    """
    from deepagents_code.config import reset_glyphs_cache

    monkeypatch.delenv("DEEPAGENTS_CODE_UI_CHARSET_MODE", raising=False)
    monkeypatch.delenv("UI_CHARSET_MODE", raising=False)
    reset_glyphs_cache()


@pytest.fixture(autouse=True)
def _clear_splash_tips_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep startup-tip assertions honest.

    A developer with this set locally would make every `not app.query(
    StartupTip)` assertion pass vacuously.
    """
    monkeypatch.delenv("DEEPAGENTS_CODE_HIDE_SPLASH_TIPS", raising=False)
    monkeypatch.delenv("DEEPAGENTS_CODE_DISABLE_MOUSE_CONTROLS", raising=False)


@pytest.fixture(autouse=True)
def _pin_invoked_name(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Pin the launch command name echoed by resume hints.

    `invoked_name()` derives from `sys.argv[0]`, which under test is the runner
    (`pytest`, `__main__.py`, a tox shim, ...) and therefore varies with how the
    suite was started. Pin it to the default console script so hint assertions
    are deterministic, and drop the process-lifetime cache around every test so
    a test that varies the launch name cannot leak it into another.
    """
    from deepagents_code._env_vars import INVOKED_AS
    from deepagents_code._invocation import (
        DEFAULT_INVOKED_NAME,
        invoked_name,
        log_nonstandard_invoked_name,
    )

    monkeypatch.setenv(INVOKED_AS, DEFAULT_INVOKED_NAME)
    invoked_name.cache_clear()
    log_nonstandard_invoked_name.cache_clear()
    yield
    invoked_name.cache_clear()
    log_nonstandard_invoked_name.cache_clear()


@pytest.fixture(autouse=True)
def _disable_prices_auto_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep cost-pricing tests from starting the genai-prices updater thread.

    The first `estimate_cost` call of a process starts the `UpdatePrices`
    daemon thread, whose hourly catalog fetch hits the network — pytest-socket
    reports it under `--disable-socket` (which `make test` passes), and the
    thread would otherwise linger for the whole test session. Set the
    production opt-out env var by default so subprocess tests inherit the same
    no-network behavior. Tests that cover the updater stand `UpdatePrices` in
    with an autospec and override this env var themselves, so the real thread
    never starts anywhere in the suite.
    """
    from deepagents_code._env_vars import PRICES_AUTO_UPDATE

    monkeypatch.setenv(PRICES_AUTO_UPDATE, "0")


@pytest.fixture(autouse=True)
def _isolate_price_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate the process-wide pricing-override state and redirect the user file.

    Suite-wide for the same reason `_disable_prices_auto_update` is: every test
    that prices a model the genai-prices catalog does not cover now reaches the
    local override loader, which reads `prices.json` from the user config
    directory. `test_session_stats.py` prices deliberately uncatalogued models
    through the real `estimate_cost`, so without this those tests read the
    developer's own `~/.deepagents/prices.json` — passing in CI and failing on
    the machine of anyone who has written one.

    The redirect goes through the `DEFAULT_CONFIG_DIR` constant the loader
    imports, with `monkeypatch`'s default `raising=True`: if that name moves, the
    production import fails and `_override_price` swallows it, so the tests must
    fail loudly here rather than patch an attribute into existence and keep
    passing. `tmp_path` starts empty, so the default state is "user has no
    override file".
    """
    import deepagents_code.model_config
    from deepagents_code import cost_tracking

    monkeypatch.setattr(deepagents_code.model_config, "DEFAULT_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(cost_tracking, "_PRICE_OVERRIDES", None)
    monkeypatch.setattr(cost_tracking, "_USER_OVERRIDE_ENTRIES", 0)
    monkeypatch.setattr(
        cost_tracking,
        "_USER_OVERRIDE_LABEL",
        f"override file {cost_tracking._USER_OVERRIDES_FILENAME!r}",
    )
    monkeypatch.setattr(cost_tracking, "_OVERRIDE_REPORTED", set())


@pytest.fixture(autouse=True)
def _clear_update_env(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent update debug/loop-guard and toggle env vars from affecting tests.

    `DEEPAGENTS_CODE_DEBUG_UPDATE` short-circuits the install path, and the
    internal `DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE` sentinel suppresses
    auto-update to break a restart loop. The sentinel can leak in not just from a
    developer shell but from a prior test exercising the production code that sets
    it, so it is cleared unconditionally. `DEEPAGENTS_CODE_AUTO_UPDATE` is read
    directly from the environment by `is_auto_update_enabled`, so a developer who
    exports it would otherwise make auto-update tests fail or pass spuriously.

    Most unit tests should not run the app startup PyPI update check at all: it
    performs DNS in a background worker, which pytest-socket reports under
    `--disable-socket` even when the app swallows the failure. Set the production
    opt-out env var by default so subprocess tests inherit the same no-network
    behavior. Tests marked `self_managed_update_check` cover the update-check
    gate directly, so they opt out of this default below.
    """
    monkeypatch.delenv("DEEPAGENTS_CODE_DEBUG_UPDATE", raising=False)
    monkeypatch.delenv("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE", raising=False)
    monkeypatch.delenv("DEEPAGENTS_CODE_AUTO_UPDATE", raising=False)
    monkeypatch.setenv("DEEPAGENTS_CODE_PLUGIN_AUTO_UPDATE", "0")

    if _self_manages_update_check(request):
        monkeypatch.delenv("DEEPAGENTS_CODE_NO_UPDATE_CHECK", raising=False)
    else:
        monkeypatch.setenv("DEEPAGENTS_CODE_NO_UPDATE_CHECK", "1")


@pytest.fixture(autouse=True)
def _disable_app_startup_update_checks(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep app startup tests from racing PyPI or user update config.

    Tests marked `self_managed_update_check` manage the gate themselves, so leave
    `is_update_check_enabled` untouched for them.
    """
    if _self_manages_update_check(request):
        return
    monkeypatch.setattr(
        "deepagents_code.update_check.is_update_check_enabled",
        lambda: False,
    )


@pytest.fixture(autouse=True)
def _skip_managed_tool_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep app startup from downloading the managed `rg` binary.

    `_ensure_managed_ripgrep` runs on app mount and fetches a ripgrep release
    from GitHub whenever no current binary is on `PATH` -- the norm on CI and
    in containers. The download happens in a worker thread and its failure is
    swallowed, but pytest-socket still warns for every blocked `getaddrinfo`
    (hundreds per run), and the "auto-install failed" toast it posts perturbs
    tests that assert on toast layout or the notification registry.

    Set the production opt-out env var so the install short-circuits before
    touching the network, and so subprocess tests inherit the same no-network
    behavior. Tests that cover the installer clear it themselves.
    """
    from deepagents_code._env_vars import OFFLINE

    monkeypatch.setenv(OFFLINE, "1")


@pytest.fixture(autouse=True)
def _clear_behavior_override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent developer behavior overrides from changing default-path tests.

    `DEEPAGENTS_HOME` is deliberately *not* cleared here. This module sets it
    at collection time so nothing touches the developer's real profile, and any
    subprocess a test spawns inherits `os.environ`. Deleting it would send such
    a child back to `~/.deepagents`.
    """
    for key in (
        "DEEPAGENTS_CODE_CURSOR_STYLE",
        "DEEPAGENTS_CODE_EXPERIMENTAL",
        "DEEPAGENTS_CODE_GOAL_AUTO_ACCEPT_CRITERIA",
        "DEEPAGENTS_CODE_MEMORY_AUTO_SAVE",
        "DEEPAGENTS_CODE_OPENAI_PROMPT_CACHE_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def _clear_external_event_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent local alpha event-listener env vars from affecting tests."""
    monkeypatch.delenv("DEEPAGENTS_CODE_EXTERNAL_EVENT_SOCKET", raising=False)
    monkeypatch.delenv("DEEPAGENTS_CODE_EXTERNAL_EVENT_SOCKET_PATH", raising=False)


@pytest.fixture(autouse=True)
def _disable_terminal_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop tests from leaking terminal control sequences to the real terminal.

    Production code constructs `DeepAgentsApp` and exercises the spinner / theme
    paths, which emit `OSC 11` (background color) and `OSC 9;4` (taskbar
    progress) via `terminal_escape.write_terminal_escape`. That writer targets
    `/dev/tty`, which pytest does not capture, so running the suite from inside
    a real terminal (e.g. an editable install) visibly recolors the developer's
    session. Opting out keeps the run inert. `test_terminal_escape.py` clears
    this var in its own fixture so its assertions still exercise the real path.
    """
    monkeypatch.setenv("DEEPAGENTS_CODE_NO_TERMINAL_ESCAPE", "1")


@pytest.fixture(autouse=True)
def _isolate_clipboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep clipboard backends in memory instead of touching the host or terminal."""
    import pyperclip
    from textual.app import App

    from deepagents_code import clipboard

    contents = ""

    def copy(text: str) -> None:
        nonlocal contents
        contents = text

    def copy_local(app: App, text: str) -> None:
        app._clipboard = text

    monkeypatch.setattr(pyperclip, "copy", copy)
    monkeypatch.setattr(pyperclip, "paste", lambda: contents)
    monkeypatch.setattr(App, "copy_to_clipboard", copy_local)
    monkeypatch.setattr(clipboard, "_copy_osc52", lambda _text: None)


@pytest.fixture(autouse=True)
def _register_theme_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make app-specific CSS variables available to all test `App` instances.

    Production code defines these in `DeepAgentsApp.get_theme_variable_defaults`
    but many tests use lightweight `App[None]` subclasses that lack the override.
    Patching the base class ensures custom mode variables resolve everywhere
    without requiring each test app to opt in.
    """
    from textual.app import App

    from deepagents_code.theme import get_css_variable_defaults

    original = App.get_theme_variable_defaults
    custom = get_css_variable_defaults(dark=True)

    def _with_custom_vars(self: App) -> dict[str, str]:
        base = original(self)
        base.update(custom)
        return base

    monkeypatch.setattr(App, "get_theme_variable_defaults", _with_custom_vars)


@pytest.fixture(autouse=True)
def _provide_app_context() -> Generator[None]:
    """Set Textual's `active_app` context var for sync widget tests.

    Many unit tests construct widgets and call `compose()` directly without a
    running Textual app. Widget code that calls `self.app` (e.g., for
    theme-aware color lookups) needs a valid app in the context. This fixture
    provides a minimal `App` instance with the default LangChain theme
    registered so that `get_theme_colors()` returns the LC brand palette
    (matching `DARK_COLORS`).
    """
    from textual._context import active_app
    from textual.app import App
    from textual.theme import Theme

    from deepagents_code import theme

    app = App()
    c = theme.DARK_COLORS
    app.register_theme(
        Theme(
            name="langchain",
            primary=c.primary,
            secondary=c.secondary,
            accent=c.accent,
            foreground=c.foreground,
            background=c.background,
            surface=c.surface,
            panel=c.panel,
            warning=c.warning,
            error=c.error,
            success=c.success,
            dark=True,
        )
    )
    app.theme = "langchain"
    token = active_app.set(app)
    try:
        yield
    finally:
        active_app.reset(token)


@pytest.fixture(autouse=True)
def _isolate_global_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the global dotenv path at a nonexistent temp file.

    `deepagents_code.config._GLOBAL_DOTENV_PATH` defaults to the developer's
    real `~/.deepagents/.env`. Code paths like `/reload` call
    `_load_dotenv(refresh_loaded=True)`, which rereads that file and can restore
    ambient variables the isolation fixtures cleared (e.g.
    `DEEPAGENTS_CODE_EXPERIMENTAL` or the MCP trust vars). Redirecting it to a
    guaranteed-absent path under `tmp_path` makes dotenv rereads inert without
    touching production behavior. Tests that exercise global dotenv loading set
    this attribute explicitly after this fixture runs.

    This only stops a reread from *restoring* cleared vars; a var already
    loaded into `os.environ` before this fixture runs is removed only if it is
    on one of the `_clear_*` denylists above. New config vars that must not
    leak from the developer's environment need to be added there.
    """
    monkeypatch.setattr(
        "deepagents_code.config._GLOBAL_DOTENV_PATH",
        tmp_path / "nonexistent-global.env",
    )


def redirect_managed_config(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Point every managed-config seam at `path`.

    The snapshot loader resolves through `resolve_managed_path`, error messages
    render `managed_config_path`, and both names are also bound at import time
    in the modules that read them. Patching one seam leaves a test reading the
    developer's real host policy file — or, worse, silently reading nothing —
    so they are redirected together.
    """
    from deepagents_code.configuration import paths, service
    from deepagents_code.configuration.paths import ResolvedManagedPath

    for module in (paths, service):
        monkeypatch.setattr(module, "managed_config_path", lambda **_kwargs: path)
        monkeypatch.setattr(
            module,
            "resolve_managed_path",
            lambda **_kwargs: ResolvedManagedPath(path),
        )


def save_warning_option(key: str, value: float) -> None:
    """Save one `[warnings]` value to the test's `config.toml`.

    Goes through the app's own config writer, which refreshes the shared config
    generation, so the app sees the value the next time it reads the option.
    """
    from deepagents_code.configuration.writer import update_user_config

    def _set(data: dict[str, Any]) -> bool:
        data.setdefault("warnings", {})[key] = value
        return True

    result = update_user_config(_set)
    assert result.ok, result.error


@pytest.fixture(autouse=True)
def _isolate_managed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point managed config at a missing file and reset its process cache.

    The managed path is fixed per platform, so without this the suite reads
    whatever policy the developer's machine (or a CI image) has installed, and
    unrelated tests change behavior. The snapshot is cached process-wide, so it
    is also cleared on both sides of every test.
    """
    from deepagents_code.configuration import service

    absent = tmp_path / "absent-managed_config.toml"
    redirect_managed_config(monkeypatch, absent)
    # The "expected a table" dedup set is process-global. Left alone, the first
    # test to trip it decides what every later test sees, and the suite runs in
    # random order.
    from deepagents_code import config_manifest

    config_manifest._warned_non_table_paths.clear()
    service.invalidate_config_sources()
    yield
    config_manifest._warned_non_table_paths.clear()
    service.invalidate_config_sources()


@pytest.fixture(autouse=True)
def _isolate_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect app-managed state and config away from the developer's data."""
    state_dir = tmp_path / ".state"
    monkeypatch.setattr("deepagents_code.model_config.DEFAULT_STATE_DIR", state_dir)
    monkeypatch.setattr(
        "deepagents_code.model_config.DEFAULT_CONFIG_PATH",
        tmp_path / "config.toml",
    )
    monkeypatch.setattr("deepagents_code.onboarding.DEFAULT_STATE_DIR", state_dir)
    # Installation-scoped and resolved at import time, so patching profile state
    # above does not move it. Left unpatched, update-path tests would contend
    # with this checkout's real tool-environment lock.
    monkeypatch.setattr(
        "deepagents_code.update_check.UPDATE_LOCK_FILE",
        state_dir / "update.lock",
    )
    # Keep ordinary create/amend goal tests free of the one-time preference
    # modal without writing files into `tmp_path` (that would pollute git and
    # empty-tree assertions). Dedicated prompt coverage clears this env var.
    monkeypatch.setenv("DEEPAGENTS_CODE_GOAL_AUTO_ACCEPT_CRITERIA", "false")

    from deepagents_code import sessions

    monkeypatch.setattr(sessions, "_db_path", None)
    sessions._message_count_cache.clear()
    sessions._initial_prompt_cache.clear()
    sessions._recent_threads_cache.clear()


@pytest.fixture(autouse=True)
def _isolate_session_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Redirect the session lock `cli_main` takes and release it afterwards.

    Installation-scoped like `UPDATE_LOCK_FILE`, so unpatched it would register
    tests as sessions of this checkout's real tool environment. Closing the
    descriptor keeps one test's registration, and its stale lock path, from
    leaking into the next.
    """
    from deepagents_code import _session_lock

    monkeypatch.setattr(
        _session_lock, "SESSION_LOCK_FILE", tmp_path / ".state" / "sessions.lock"
    )
    yield
    if _session_lock._held_fd is not None:
        os.close(_session_lock._held_fd)
        _session_lock._held_fd = None


@pytest.fixture(autouse=True)
def _isolate_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect ChatInput history to a temp file.

    Without this, every test that mounts a `ChatInput` widget writes to the
    real `~/.deepagents/.state/history.jsonl`, causing duplicate/stale
    entries that persist across test runs and branch switches.
    """
    monkeypatch.setattr(
        "deepagents_code.tui.widgets.chat_input._default_history_path",
        lambda: tmp_path / "history.jsonl",
    )


@pytest.fixture(autouse=True)
def _clear_kitty_kbd_probe_cache() -> None:
    """Reset the `functools.cache` on the kitty-keyboard-protocol probe.

    The probe is cached for the lifetime of the process in production,
    but stale state leaks across tests that patch the probe function or
    rely on platform-specific behaviour. Clearing on every test keeps
    results deterministic regardless of file order or `pytest-xdist`
    sharding.
    """
    from deepagents_code.terminal_capabilities import supports_kitty_keyboard_protocol

    supports_kitty_keyboard_protocol.cache_clear()


@pytest.fixture(autouse=True)
def _clear_deepagents_version_cache() -> None:
    """Reset the process-lifetime cache on the SDK version lookup.

    Tests patch `resolve_sdk_version` to drive `_get_deepagents_version`, so a
    value cached by an earlier test would mask the patch.
    """
    from deepagents_code.config import _get_deepagents_version

    _get_deepagents_version.cache_clear()


@pytest.fixture(autouse=True)
def _clear_langsmith_owner_cache() -> None:
    """Reset the process-lifetime cache of LangSmith trace-owner lookups."""
    from deepagents_code import _langsmith_owner

    _langsmith_owner._cache.clear()


@pytest.fixture
def drain_modal_commands() -> DrainModalCommands:
    """Await the confirmation continuations that slash commands detach.

    `/update` and `/install <pkg> --package` hand their confirmation modals to
    `DeepAgentsApp._schedule_off_message_pump`, so the command handler returns
    before the confirmed work runs. Tests await the detached tasks instead of
    relying on pump scheduling order.

    Unlike a bare `gather(..., return_exceptions=True)`, this re-raises the first
    real failure: a continuation that crashes must fail its test loudly rather
    than leave a downstream `assert_awaited_once` to report the symptom without
    the traceback.

    Returns:
        An async callable taking the app whose continuations should be awaited.
    """

    async def _drain(app: DeepAgentsApp) -> None:
        while pending := [
            task for task in app._modal_command_tasks.values() if not task.done()
        ]:
            for result in await asyncio.gather(*pending, return_exceptions=True):
                if isinstance(result, asyncio.CancelledError):
                    continue
                if isinstance(result, BaseException):
                    raise result

    return _drain


@pytest.fixture
def wait_for_modal() -> WaitForModal:
    """Pump the app until a modal is (or is no longer) the active screen.

    Raises `AssertionError` on timeout rather than returning silently, so a
    modal that never resolves fails here with a readable message instead of
    wedging the next `await` and surfacing as a bare pytest-timeout.

    Returns:
        An async callable taking the pilot, the modal class, and whether to wait
            for the modal to appear (`present=True`) or go away.
    """

    async def _wait(
        pilot: Pilot[None],
        screen_type: type[Screen[Any]],
        *,
        present: bool,
        wait_seconds: float = 3.0,
    ) -> None:
        deadline = wait_seconds
        step = 0.05
        while deadline > 0:
            await pilot.pause(step)
            if isinstance(pilot.app.screen, screen_type) is present:
                return
            deadline -= step
        state = "appear" if present else "go away"
        msg = (
            f"{screen_type.__name__} did not {state} within {wait_seconds}s; "
            f"active screen is {type(pilot.app.screen).__name__}"
        )
        raise AssertionError(msg)

    return _wait


_SHARD_PLAN_KEY = pytest.StashKey["ShardPlan | None"]()


def _shard_plan(config: pytest.Config) -> ShardPlan | None:
    """Build this runner's shard plan once per session (see `_sharding`).

    Returns:
        The plan, or `None` when `PYTEST_SHARD` is unset or `1/1`.
    """
    if _SHARD_PLAN_KEY not in config.stash:
        shard = parse_shard(os.environ.get("PYTEST_SHARD", ""))
        config.stash[_SHARD_PLAN_KEY] = (
            None
            if shard is None
            else plan_shards(discover_test_files(), load_weights(), *shard)
        )
    return config.stash[_SHARD_PLAN_KEY]


def _relative_test_path(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(UNIT_TESTS_DIR).as_posix()
    except ValueError:
        return None


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip collecting test files another CI shard owns.

    Returns:
        `True` to skip the file, `None` to leave the decision to pytest.
    """
    plan = _shard_plan(config)
    if plan is None or not collection_path.is_file():
        return None
    relative = _relative_test_path(collection_path)
    if relative is None or plan.collects(relative):
        return None
    return True


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep this CI shard's share of the files every shard collects.

    Owned files arrive whole; files too large for one shard (and any file
    outside the plan) are split by a stable hash of the node ID.
    """
    plan = _shard_plan(config)
    if plan is None:
        return
    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        relative = _relative_test_path(Path(item.path))
        keep = relative is None or plan.keeps(relative, item.nodeid)
        (selected if keep else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    items[:] = selected


@pytest.hookimpl(wrapper=True)
def pytest_sessionfinish() -> Generator[None]:
    """Close any debug-log file handlers still attached at session end.

    Companion to `_close_leaked_debug_handlers`, which is setup-only and so
    sweeps *before* each test — leaving nothing to sweep after the last one. A
    handler installed during that final test would otherwise stay attached, and
    its file open, for the remainder of the process.

    This is a tidiness guarantee, not a warning fix: `logging.shutdown()` runs
    at `atexit` and closes still-attached handlers, so an unswept handler does
    not produce a `ResourceWarning` at interpreter exit.
    """
    try:
        return (yield)
    finally:
        _sweep_debug_handlers()


def _sweep_debug_handlers() -> None:
    """Detach and close leaked `configure_debug_logging` file handlers.

    `configure_debug_logging` tags the `FileHandler`s it installs with
    `_DEBUG_HANDLER_ATTR`. Leaving one attached is not itself the bug: the
    logger holds a strong reference, so the handler is not collected. The
    failure comes one step later, when some *other* test clears or replaces
    that logger's handlers and drops the last reference — the GC then reports
    the unclosed file as a `PytestUnraisableExceptionWarning` against whichever
    test happens to be running, which is why the blame lands on an innocent
    test.
    """
    import logging

    from deepagents_code._debug import _DEBUG_HANDLER_ATTR

    for name in list(logging.root.manager.loggerDict):
        target = logging.getLogger(name)
        for handler in target.handlers[:]:
            if isinstance(handler, logging.FileHandler) and getattr(
                handler, _DEBUG_HANDLER_ATTR, False
            ):
                target.removeHandler(handler)
                handler.close()


@pytest.fixture
def sweep_debug_handlers() -> Callable[[], None]:
    """Expose `_sweep_debug_handlers` so tests can pin its behaviour.

    The sweep runs autouse at setup, before any test body, so a test cannot
    otherwise observe it acting on handlers the test itself installed.
    """
    return _sweep_debug_handlers


@pytest.fixture(autouse=True)
def _close_leaked_debug_handlers() -> None:
    """Sweep debug-log file handlers installed before each test starts.

    `deepagents_code.__init__` calls `configure_debug_logging` at import time,
    so a `DEEPAGENTS_CODE_DEBUG` exported in the environment (a developer shell,
    or a CI runner configured that way) attaches a real file handler to the
    package logger before collection — and per-test checks then blame whichever
    test first clears that logger's handlers. `config._quiet_sdk_logging` is the
    other producer, tagging handlers on every SDK and MCP transport logger it
    touches; the sweep walks the whole `loggerDict`, so both are in scope.

    Individual tests are responsible for closing handlers they install
    themselves; this only catches ones leaked from import time or from a prior
    test that forgot. Sweeping rather than failing on a stray handler does mean
    a test that forgets to close its own now passes quietly — accepted because
    the goal here is to stop misattributed failures, and a detect-and-fail
    variant would reintroduce them for the import-time handler nobody owns.
    """
    _sweep_debug_handlers()


def resolve_option_for_test(
    option: ConfigOption[object],
    *,
    toml_data: dict[str, Any],
    managed_toml_data: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    """Resolve `option` through production code, returning `(value, source)`.

    Stand-in for the retired `resolve_scalar` wrapper. It delegates to
    `_resolve_option` rather than rebuilding the resolver, so the assertions
    that ride on it -- especially the `caplog` ones -- exercise the shipped
    resolution and diagnostics path instead of a copy maintained in the test
    suite. Three modules kept private copies that did rebuild it, which left
    roughly forty logging assertions verifying test scaffolding.

    Args:
        option: Manifest option to resolve.
        toml_data: User `config.toml` table for this resolution.
        managed_toml_data: Managed table. Omit for the process snapshot, which
            `_isolate_managed_config` points at an absent file and
            `redirect_managed_config` repoints per test.

    Returns:
        The resolved value and its compatibility source label.
    """
    from deepagents_code.config_manifest import (
        _emit_ranked_diagnostics,
        _ranked_source,
        _resolve_option,
    )

    resolved = _resolve_option(
        option, toml_data=toml_data, managed_toml_data=managed_toml_data
    )
    _emit_ranked_diagnostics(option, resolved)
    return resolved.value, _ranked_source(resolved)


_PATHS_BINDING_MODULES: tuple[str, ...] = (
    "agent",
    "app",
    "client.launch.server",
    "config",
    "main",
    "managed_tools",
    "mcp_auth",
    "mcp_tools",
    "model_config",
    "skills.commands",
    "tui.widgets.agent_selector",
    "tui.widgets.auth",
    "tui.widgets.launch_init",
    "tui.widgets.model_selector",
    "tui.widgets.notification_center",
    "ui",
    "update_check",
)
"""Modules that bind `PATHS` with `from ... import PATHS` at import time.

Those bindings are made once, so patching `deepagents_code._paths.PATHS` alone
does **not** reach them — only the late-bound `get_deepagents_home()` readers
follow it. `install_profile_snapshot` patches every name here so a test does
not have to know which binding style its subject uses.

Do not maintain this by hand.
`test_paths.TestPathsBindingModulesDrift` parses every module under
`deepagents_code` and fails when this tuple does not match what it finds. A
module missing here is the dangerous direction: `install_profile_snapshot`
would silently not patch it, and the test using the fixture would read the
developer's real profile and still pass.
"""


class InstallProfileSnapshot(Protocol):
    """Install a synthetic frozen path snapshot for the duration of a test."""

    def __call__(
        self,
        root: Path | str | None,
        *,
        launch_home: Path,
    ) -> DeepAgentsPathSnapshot:
        """Install the snapshot and return it."""
        ...


@pytest.fixture
def install_profile_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> InstallProfileSnapshot:
    """Return a callable that installs a synthetic `PATHS` snapshot.

    `PATHS` is a frozen launch-time snapshot, so a test that needs a different
    profile root must replace the whole object — in `_paths` *and* in every
    module that bound it at import.

    Returns:
        A callable taking the configured `DEEPAGENTS_HOME` value (or `None` for
        the default profile) plus the launch home, returning the snapshot.
    """
    import sys

    from deepagents_code._paths import _capture_paths

    def _install(
        root: Path | str | None, *, launch_home: Path
    ) -> DeepAgentsPathSnapshot:
        configured = None if root is None else str(root)
        snapshot = _capture_paths(configured, launch_home=launch_home)
        monkeypatch.setattr("deepagents_code._paths.PATHS", snapshot)
        # Patch only what is already imported. Importing the rest would pull
        # `app`/`main` into every test that just needs a profile root.
        for name in _PATHS_BINDING_MODULES:
            module = sys.modules.get(f"deepagents_code.{name}")
            if module is not None:
                monkeypatch.setattr(module, "PATHS", snapshot, raising=False)
        return snapshot

    return _install
