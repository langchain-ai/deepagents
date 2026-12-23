"""CLI commands for the `auth` group: manage stored provider credentials.

These subcommands mirror the in-TUI `/auth` modal verbs so credentials can be
managed non-interactively (dotfile bootstrap, CI, remote boxes) without
launching the Textual app:

- `auth list` — one row per known provider with its resolution status.
- `auth set <provider>` — store an API key read from stdin (preferred) or,
    with `--from-env VAR`, copied from a process environment variable.
- `auth remove <provider>` — delete a stored credential (aliases `rm`/`delete`).
- `auth status <provider>` — print the resolution source (`stored`,
    `env: VAR`, `missing`, ...) for one provider.
- `auth path` — print the resolved `auth.json` path.
- `auth login [langsmith]` — sign in to LangSmith through the browser.
- `auth login <provider>` — interactive sign-in for ACP clients: store a model
    provider's key in a small Textual app, pick a model if none is saved, and
    exit `0` only when a new session would start.
- `auth logout [langsmith]` — sign out of LangSmith.

Security notes:

- The key value is never echoed, logged, or printed back. `set` defaults to
    reading from stdin so the key never lands in shell history or argv, and it
    refuses an interactive TTY (use `--from-env` instead) so an accidental
    invocation cannot hang waiting on input.
- `set` and `remove` route through `auth_store`, so chmod warnings from the
    store rewrite (the same path the TUI uses) are surfaced on stderr.

Help rendering for a bare `auth` invocation is served by `ui.show_auth_help`,
which does not import this module. The heavy `model_config` imports here are
function-local so a bare `auth`/`auth -h` invocation stays on the startup fast
path (`parse_args` imports this module only for its light top-level imports).
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

    from deepagents_code.model_config import ProviderAuthStatus
    from deepagents_code.model_readiness import LaunchOptions


def _lazy_ui_help(fn_name: str) -> Callable[[], None]:
    """Return a callable that lazily imports and invokes a `ui` help function."""

    def _show() -> None:
        from deepagents_code import ui

        getattr(ui, fn_name)()

    return _show


def setup_auth_parser(
    subparsers: Any,  # noqa: ANN401
    *,
    make_help_action: Callable[[Callable[[], None]], type[argparse.Action]],
) -> None:
    """Register the `dcode auth` command group.

    Args:
        subparsers: The `argparse` subparsers object from the top-level CLI
            parser, onto which the `auth` command group is attached.
        make_help_action: Factory that wraps a `show_*` callable into an
            `argparse.Action` so `-h/--help` renders the hand-maintained
            help screen from `deepagents_code.ui`.
    """
    auth_parser = subparsers.add_parser(
        "auth",
        help="Manage stored model-provider credentials",
        add_help=False,
    )
    auth_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )
    auth_sub = auth_parser.add_subparsers(dest="auth_command")

    list_parser = auth_sub.add_parser(
        "list",
        aliases=["ls"],
        help="List providers and their credential status",
        add_help=False,
    )
    list_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )

    set_parser = auth_sub.add_parser(
        "set",
        help="Store an API key for a provider (key read from stdin)",
        add_help=False,
    )
    set_parser.add_argument("provider", help="Provider name (e.g. anthropic)")
    set_parser.add_argument(
        "--from-env",
        dest="from_env",
        metavar="VAR",
        default=None,
        help="Copy the key from this environment variable instead of stdin",
    )
    set_parser.add_argument(
        "--project",
        dest="project",
        metavar="NAME",
        default=None,
        help="With `set langsmith`, set a custom LangSmith project name",
    )
    set_parser.add_argument(
        "--base-url",
        dest="base_url",
        metavar="URL",
        default=None,
        help=(
            "Pair an endpoint with the key. For `set langsmith`, accepts the "
            "`us`/`eu` region shorthands or a full URL"
        ),
    )
    set_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )

    login_parser = auth_sub.add_parser(
        "login",
        help="Sign in to LangSmith through the browser, or to a model provider",
        add_help=False,
    )
    login_parser.add_argument(
        "provider",
        nargs="?",
        default=None,
        help=(
            "What to sign in to: `langsmith` (the default) or a model provider "
            "(e.g. anthropic), which stores its key and picks a model"
        ),
    )
    login_parser.add_argument(
        "--base-url",
        dest="base_url",
        metavar="URL",
        default=None,
        help="LangSmith to sign in to: the `us`/`eu` region shorthands or a full URL",
    )
    login_parser.add_argument(
        "--no-browser",
        dest="no_browser",
        action="store_true",
        help="Print the sign-in page instead of opening a browser on it",
    )
    login_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )

    logout_parser = auth_sub.add_parser(
        "logout",
        help="Sign out of LangSmith",
        add_help=False,
    )
    logout_parser.add_argument(
        "provider",
        nargs="?",
        default=None,
        help="What to sign out of. Only `langsmith` so far, so it may be left out",
    )
    logout_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )

    remove_parser = auth_sub.add_parser(
        "remove",
        aliases=["rm", "delete"],
        help="Remove a stored credential for a provider",
        add_help=False,
    )
    remove_parser.add_argument("provider", help="Provider name (e.g. anthropic)")
    remove_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )

    status_parser = auth_sub.add_parser(
        "status",
        help="Show the credential resolution source for one provider",
        add_help=False,
    )
    status_parser.add_argument(
        "provider",
        nargs="?",
        default=None,
        metavar="provider",
        help="Provider name (e.g. anthropic)",
    )
    status_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )

    path_parser = auth_sub.add_parser(
        "path",
        help="Print the resolved auth.json path",
        add_help=False,
    )
    path_parser.add_argument(
        "-h",
        "--help",
        action=make_help_action(_lazy_ui_help("show_auth_help")),
    )


def run_auth_command(args: argparse.Namespace) -> int:
    """Dispatch a parsed `dcode auth` invocation.

    Returns:
        Process exit code (`0` on success, non-zero on error).
    """
    command = getattr(args, "auth_command", None)
    if command in {"list", "ls"}:
        return _run_list()
    if command == "set":
        return _run_set(
            args.provider,
            from_env=args.from_env,
            project=getattr(args, "project", None),
            base_url=getattr(args, "base_url", None),
        )
    if command in {"remove", "rm", "delete"}:
        return _run_remove(args.provider)
    if command == "status":
        return _run_status(getattr(args, "provider", None))
    if command == "path":
        return _run_path()
    if command == "login":
        return _run_login(args)
    if command == "logout":
        if refusal := _no_browser_sign_in(getattr(args, "provider", None)):
            print(f"Error: {refusal}", file=sys.stderr)  # noqa: T201
            return 1
        return _run_logout()
    from deepagents_code.ui import show_auth_help

    show_auth_help()
    return 0


def _resolution_label(status: ProviderAuthStatus) -> str:
    """Render a provider's auth status as a plain-text resolution source.

    Mirrors the badges the `/auth` modal shows (`stored`, `env: VAR`,
    `missing`) so debugging "why isn't my key picked up?" is one command.

    Returns:
        A short, terminal-safe label describing where credentials resolve from.
    """
    from deepagents_code.model_config import (
        ProviderAuthSource,
        ProviderAuthState,
        resolved_env_var_name,
    )

    state = status.state
    if state is ProviderAuthState.CONFIGURED:
        if status.source is ProviderAuthSource.STORED:
            return "stored"
        if status.source is ProviderAuthSource.ENV and status.env_var:
            return f"env: {resolved_env_var_name(status.env_var)}"
        return "configured"
    if state is ProviderAuthState.MISSING:
        return "missing"
    if state is ProviderAuthState.NOT_REQUIRED:
        return status.detail or "no API key required"
    if state is ProviderAuthState.IMPLICIT:
        return status.detail or "implicit auth"
    if state is ProviderAuthState.MANAGED:
        return status.detail or "custom auth"
    # Catch-all for `ProviderAuthState.UNKNOWN` and any state added later, so a
    # new enum member degrades to a readable label rather than raising here.
    return status.detail or "credentials unknown"


def _known_providers() -> tuple[list[str], str | None]:
    """Return the providers shown by `list`/`status` plus a store-warning.

    Matches the `/auth` manager's set: well-known providers whose integration
    package is installed, plus any provider with a stored credential or an
    `api_key_env` declared in `config.toml` (always shown so stale keys can be
    cleaned up and explicit declarations stay visible).

    A corrupt store collapses the stored-credential arm to the empty set (so a
    stored-only provider silently drops out of the listing). When that happens
    the corruption message is returned as the second tuple element so the
    caller can surface it on stderr; the provider list alone is not authoritative
    when this is non-`None`. Returning the message as data (rather than relying
    on a sibling `_warn_if_store_unreadable` re-read) reads `auth.json` once,
    removing the double-read and the TOCTOU window between the two reads.

    Returns:
        A `(providers, warning)` tuple: the sorted provider names, and the
            corrupt-store message when the store is present but unreadable, else
            `None`.
    """
    from deepagents_code import auth_store
    from deepagents_code.model_config import (
        CODEX_PROVIDER,
        PROVIDER_API_KEY_ENV,
        SERVICE_API_KEY_ENV,
        ModelConfig,
        get_available_models,
    )

    warning: str | None = None
    try:
        stored = set(auth_store.list_configured_providers())
    except RuntimeError as exc:
        warning = str(exc)
        stored = set()
    config = ModelConfig.load()
    config_providers = {
        name for name, cfg in config.providers.items() if cfg.get("api_key_env")
    }
    installed = set(get_available_models().keys())
    well_known_installed = set(PROVIDER_API_KEY_ENV) & installed
    # `openai_codex` uses ChatGPT OAuth through `langchain-openai`, so it has
    # no API-key env var entry. Mirror the TUI auth manager by showing it when
    # the OpenAI integration was discovered.
    codex_installed = {CODEX_PROVIDER} if "openai" in installed else set()
    # Non-model services (Tavily web search, LangSmith tracing) are always
    # shown — they are configurable here regardless of any backing package —
    # so the CLI listing matches the TUI `/auth` manager.
    services = set(SERVICE_API_KEY_ENV)
    providers = sorted(
        well_known_installed | codex_installed | stored | config_providers | services
    )
    return providers, warning


def _print_store_warning(message: str) -> None:
    """Print a corrupt-store diagnostic to stderr."""
    print(f"Warning: {message}", file=sys.stderr)  # noqa: T201


def _warn_if_store_unreadable() -> None:
    """Print a stderr warning when the credential store is present but corrupt.

    Used by `status`, which prints a single requested row and so does not go
    through `_known_providers` (whose return value already carries the
    corruption message for the `list` path).

    `get_provider_auth_status` (via `model_config._has_stored_credential`)
    swallows a corrupt-store `RuntimeError` and reports `missing`/env-only,
    which would otherwise make `status` silently misreport a provider whose
    stored key cannot be read. The TUI surfaces this with a banner in the
    `/auth` modal; this is the CLI equivalent so the printed row is not taken
    as authoritative when the store is broken.
    """
    from deepagents_code import auth_store

    try:
        auth_store.list_configured_providers()
    except RuntimeError as exc:
        _print_store_warning(str(exc))


def _print_rows(providers: list[str]) -> None:
    """Print one `<provider>  <status>` row per provider, column-aligned."""
    from deepagents_code.model_config import (
        get_provider_auth_status,
        get_service_auth_status,
        is_service,
    )

    if not providers:
        return
    width = max(len(name) for name in providers)
    for provider in providers:
        status = (
            get_service_auth_status(provider)
            if is_service(provider)
            else get_provider_auth_status(provider)
        )
        label = _signed_in_label(provider, status) or _resolution_label(status)
        # Plain stdout so rows stay greppable/pipeable, not Rich-styled.
        print(f"{provider.ljust(width)}  {label}")  # noqa: T201


def _signed_in_label(provider: str, status: ProviderAuthStatus) -> str | None:
    """Return the LangSmith row's label when a browser sign-in stands in for a key.

    A configured API key still wins, here as in the LangSmith SDK, so the row
    keeps its usual label whenever one is set.

    Returns:
        The label, or `None` when the row should keep its usual one.
    """
    from deepagents_code.model_config import ProviderAuthState, is_langsmith

    if not is_langsmith(provider) or status.state is not ProviderAuthState.MISSING:
        return None
    from deepagents_code.integrations import langsmith_sign_in

    session = langsmith_sign_in.get_session()
    if session is None:
        return None
    from deepagents_code import _sign_in_tracing

    tracing = "on" if _sign_in_tracing.is_on() else "off"
    return f"signed in: {_host(session.api_url)} (tracing {tracing})"


def _host(url: str) -> str:
    """Return the host part of `url`, or `url` itself when it has none."""
    from urllib.parse import urlsplit

    return urlsplit(url).netloc or url


def _run_list() -> int:
    """Print every known provider and its credential status.

    Returns:
        Process exit code (`0`).
    """
    providers, warning = _known_providers()
    if warning is not None:
        _print_store_warning(warning)
    if not providers:
        print("No providers found.")  # noqa: T201
        return 0
    _print_rows(providers)
    return 0


def _run_status(provider: str | None) -> int:
    """Print the resolution source for one provider.

    Returns:
        Process exit code (`0` on success, `1` when the provider is omitted).
    """
    if provider is None:
        print(  # noqa: T201
            "Error: auth status requires a provider. "
            "Use `dcode auth list` to show all providers.",
            file=sys.stderr,
        )
        return 1
    _warn_if_store_unreadable()
    _print_rows([provider])
    return 0


def _run_set(
    provider: str,
    *,
    from_env: str | None,
    project: str | None,
    base_url: str | None,
) -> int:
    """Store an API key for `provider`, reading it from env or stdin.

    Returns:
        Process exit code (`0` on success, `1` on a recoverable input error).
    """
    from deepagents_code.config import is_http_url, normalize_langsmith_endpoint
    from deepagents_code.model_config import (
        CODEX_PROVIDER,
        LANGSMITH_SERVICE,
        is_langsmith,
    )

    if provider == CODEX_PROVIDER:
        print(  # noqa: T201
            "Error: openai_codex uses ChatGPT OAuth, not API keys. "
            "Run `/auth` and select openai_codex to sign in.",
            file=sys.stderr,
        )
        return 1

    if project is not None and not is_langsmith(provider):
        print(  # noqa: T201
            f"Error: --project is only valid for {LANGSMITH_SERVICE}.",
            file=sys.stderr,
        )
        return 1

    # Resolve --base-url before reading the store: a malformed value is a clean
    # input error. `None` means "not passed" (preserve the stored endpoint); an
    # explicit empty string clears it. LangSmith accepts the `us`/`eu` region
    # shorthands; any non-empty value must be an http(s) URL so the key is never
    # paired with a non-HTTP endpoint.
    base_url_override: str | None = None
    if base_url is not None:
        base_url_override = (
            normalize_langsmith_endpoint(base_url)
            if is_langsmith(provider)
            else base_url.strip()
        )
        if base_url_override and not is_http_url(base_url_override):
            print(  # noqa: T201
                "Error: --base-url must be an http(s) URL.",
                file=sys.stderr,
            )
            return 1

    import os

    from deepagents_code import auth_store

    if from_env is not None:
        key = os.environ.get(from_env)
        if not key or not key.strip():
            print(  # noqa: T201
                f"Error: environment variable {from_env} is not set or is empty.",
                file=sys.stderr,
            )
            return 1
    else:
        if sys.stdin.isatty():
            print(  # noqa: T201
                "Error: refusing to read an API key from an interactive terminal.\n"
                f"Pipe the key via stdin (e.g. `echo $KEY | dcode auth set {provider}`)"
                " or use --from-env VAR.",
                file=sys.stderr,
            )
            return 1
        key = sys.stdin.read()
        if not key.strip():
            # Mirror the `--from-env` empty-var message so an empty pipe gives a
            # specific, actionable error here rather than the generic
            # "API key cannot be empty" `ValueError` raised later by
            # `set_stored_key`. The key value is never echoed.
            print(  # noqa: T201
                "Error: no API key received on stdin.",
                file=sys.stderr,
            )
            return 1

    try:
        # Preserve a previously stored project/endpoint unless `--project` /
        # `--base-url` overrides it (an explicit empty value clears it). Resolved
        # inside the try so a corrupt store surfaces as a clean error, not a
        # traceback.
        stored_project = (
            project if project is not None else auth_store.get_stored_project(provider)
        )
        stored_base_url = (
            base_url_override
            if base_url is not None
            else auth_store.get_stored_base_url(provider)
        )
        outcome = auth_store.set_stored_key(
            provider,
            key,
            base_url=stored_base_url,
            project=stored_project,
        )
    except (ValueError, RuntimeError) as exc:
        # `auth_store` messages never include the secret value. `ValueError`
        # carries a short fragment, `RuntimeError` a full sentence with a hint;
        # print verbatim so the two stay consistent and free of double periods.
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1

    for warning in outcome.warnings:
        print(f"Warning: {warning}", file=sys.stderr)  # noqa: T201
    print(f"Stored credential for {provider}.")  # noqa: T201
    return 0


def _run_remove(provider: str) -> int:
    """Delete a stored credential for `provider`.

    Returns:
        Process exit code (`0`).
    """
    from deepagents_code.model_config import CODEX_PROVIDER

    if provider == CODEX_PROVIDER:
        from deepagents_code.integrations import openai_codex

        try:
            removed = openai_codex.logout()
        except OSError as exc:
            print(  # noqa: T201
                f"Error: failed to remove stored credential for {provider}: {exc}",
                file=sys.stderr,
            )
            return 1
        if removed:
            print(f"Removed stored credential for {provider}.")  # noqa: T201
        else:
            print(f"No stored credential for {provider}.")  # noqa: T201
        return 0

    from deepagents_code import auth_store

    try:
        was_sign_in = auth_store.uses_sign_in(provider)
        result = auth_store.delete_stored_key(provider)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    # Surface chmod warnings on the rewritten store, symmetric with `set`.
    for warning in result.warnings:
        print(f"Warning: {warning}", file=sys.stderr)  # noqa: T201
    if result.removed and was_sign_in:
        from deepagents_code._invocation import invoked_name

        # Nothing secret was stored, only the choice to trace with the sign-in.
        print(  # noqa: T201
            f"Tracing with your {provider} sign-in is off. You are still signed "
            f"in; `{invoked_name()} auth logout` signs you out."
        )
    elif result.removed:
        print(f"Removed stored credential for {provider}.")  # noqa: T201
    else:
        print(f"No stored credential for {provider}.")  # noqa: T201
    return 0


def _run_path() -> int:
    """Print the resolved `auth.json` path.

    Returns:
        Process exit code (`0`).
    """
    from deepagents_code import auth_store

    print(auth_store.auth_path())  # noqa: T201
    return 0


def _run_login(args: argparse.Namespace) -> int:
    """Sign in to LangSmith or, when one is named, to a model provider.

    Returns:
        Process exit code from the sign-in that ran.
    """
    provider = getattr(args, "provider", None)
    base_url = getattr(args, "base_url", None)
    no_browser = getattr(args, "no_browser", False)
    if _is_langsmith(provider):
        return _run_langsmith_login(base_url=base_url, open_browser=not no_browser)
    if base_url or no_browser:
        print(  # noqa: T201
            "Error: `--base-url` and `--no-browser` only apply to signing in to "
            f"langsmith, not {provider}.",
            file=sys.stderr,
        )
        return 1
    return _run_provider_login(args)


def _is_langsmith(provider: str | None) -> bool:
    """Whether `login` or `logout` is for LangSmith, named or implied.

    Returns:
        `True` when `provider` is left out or is LangSmith.
    """
    return provider is None or provider.casefold() == "langsmith"


def _run_provider_login(args: argparse.Namespace) -> int:
    """Run the interactive sign-in app and report whether dcode is ready.

    ACP clients run this in a terminal and treat exit `0` as signed in, so `0`
    means a new session would start: a permitted model resolves, its provider
    has credentials, and it constructs. ACP clients append `auth login` to
    their launch args, so a launch `--model` (and the flags that change how it
    constructs) are what their sessions use; check those.

    Returns:
        Process exit code (`0` when ready, `1` otherwise).
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(  # noqa: T201
            "Error: `auth login` needs an interactive terminal.\n"
            "To store a key without one, pipe it to `dcode auth set <provider>`.",
            file=sys.stderr,
        )
        return 1
    try:
        options = _launch_options(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1

    from deepagents_code.model_readiness import CanStart
    from deepagents_code.tui.auth_login import run_login

    outcome = run_login(
        getattr(args, "provider", None),
        model_override=getattr(args, "model", None),
        options=options,
    )
    if isinstance(outcome, CanStart):
        print(f"Signed in. New sessions use {outcome.model_spec}.")  # noqa: T201
        return 0
    reason = outcome.message.rstrip(".")
    print(f"Error: not signed in: {reason}.", file=sys.stderr)  # noqa: T201
    return 1


def _launch_options(args: argparse.Namespace) -> LaunchOptions:
    """Read the launch flags that change how the session model constructs.

    Returns:
        The parsed options.

    Raises:
        ValueError: When `--model-params` or `--profile-override` is invalid.
    """  # noqa: DOC502 - raised by `parse_json_object_flag`
    from deepagents_code.config import parse_json_object_flag
    from deepagents_code.model_readiness import LaunchOptions

    return LaunchOptions(
        model_params=parse_json_object_flag(
            getattr(args, "model_params", None), "--model-params"
        ),
        profile_overrides=parse_json_object_flag(
            getattr(args, "profile_override", None), "--profile-override"
        ),
        max_retries=getattr(args, "max_retries", None),
    )


def _no_browser_sign_in(provider: str | None) -> str | None:
    """Say why `provider` cannot be signed in to through the browser.

    Args:
        provider: The provider named after `logout`, if one was.

    Returns:
        A sentence for the person, or `None` for LangSmith, named or implied.
    """
    if _is_langsmith(provider):
        return None
    from deepagents_code._invocation import invoked_name

    return (
        f"browser sign-in is only for langsmith, not {provider}. "
        f"Use `{invoked_name()} auth set {provider}` to store an API key."
    )


def _run_langsmith_login(*, base_url: str | None, open_browser: bool) -> int:
    """Sign in to LangSmith through the browser and trace with the sign-in.

    Returns:
        Process exit code (`0` on success, `1` when the sign-in did not finish
            or tracing was not set up, `130` when interrupted).
    """
    import asyncio

    from deepagents_code.config import normalize_langsmith_endpoint
    from deepagents_code.integrations import langsmith_sign_in

    api_url = normalize_langsmith_endpoint(base_url) if base_url else None
    try:
        session = asyncio.run(
            langsmith_sign_in.sign_in(api_url=api_url, open_browser=open_browser)
        )
    except langsmith_sign_in.LangSmithSignInError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    except KeyboardInterrupt:
        print("\nSign-in cancelled.", file=sys.stderr)  # noqa: T201
        return 130
    print(f"Signed in to LangSmith ({_host(session.api_url)}).")  # noqa: T201
    return _trace_with_sign_in()


def _trace_with_sign_in() -> int:
    """Set dcode to trace with the sign-in just made, and say so.

    Signing in here is the same opt-in to tracing as storing a key with
    `auth set langsmith`. A stored API key is left in place, since the two are
    alternatives and the key is the one the LangSmith SDK would use.

    Returns:
        Process exit code (`0` on success, `1` when the choice was not saved).
    """
    from deepagents_code import _sign_in_tracing
    from deepagents_code._invocation import invoked_name

    name = invoked_name()
    try:
        warnings = _sign_in_tracing.turn_on()
    except _sign_in_tracing.StoredApiKeyError:
        print(  # noqa: T201
            f"{name} still traces with the stored LangSmith API key. Run "
            f"`{name} auth remove langsmith`, then `{name} auth login` "
            "again, to trace with your sign-in instead."
        )
        return 0
    except RuntimeError as exc:
        print(f"Error: signed in, but tracing was not set up: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)  # noqa: T201
    print(  # noqa: T201
        f"Tracing is on: {name} records its sessions to your LangSmith "
        "workspace. Pause it with DEEPAGENTS_CODE_LANGSMITH_TRACING=false, or "
        f"turn it off with `{name} auth remove langsmith`."
    )
    return 0


def _run_logout() -> int:
    """Sign out of LangSmith.

    Returns:
        Process exit code (`0` on success, `1` when the session could not be
            removed).
    """
    import asyncio

    from deepagents_code.integrations import langsmith_sign_in

    try:
        ended = asyncio.run(langsmith_sign_in.sign_out())
    except langsmith_sign_in.LangSmithSignInError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    print("Signed out of LangSmith." if ended else "Not signed in to LangSmith.")  # noqa: T201
    return _stop_tracing_with_sign_in()


def _stop_tracing_with_sign_in() -> int:
    """Forget the choice to trace with a sign-in that has just ended.

    Returns:
        Process exit code (`0` on success, `1` when the choice was not removed).
    """
    from deepagents_code import _sign_in_tracing

    try:
        warnings = _sign_in_tracing.turn_off()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)  # noqa: T201
    return 0
