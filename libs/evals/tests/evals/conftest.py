from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Literal

import pytest
from langchain.chat_models import init_chat_model

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

import deepagents
from deepagents import __version__ as deepagents_version

from tests.evals.harnesses import (
    DEFAULT_HARNESS,
    HARNESS_SUBSETS,
    HARNESSES,
    make_agent_factory,
)

pytest_plugins = ["tests.evals.pytest_reporter"]


def _parse_openrouter_providers(value: str) -> list[str]:
    """Split a comma-separated provider spec into OpenRouter's `only` list."""
    # Keep this local so eval model setup does not import Harbor/LangSmith helpers
    # during pytest collection.
    parts = [part.strip() for part in value.split(",")]
    providers = [part for part in parts if part]
    if not providers:
        msg = "openrouter_provider must contain at least one non-empty provider name"
        raise ValueError(msg)
    return providers


def pytest_configure(config: pytest.Config) -> None:
    """Register custom marks and fail fast if LangSmith tracing is not enabled.

    All eval tests require `@pytest.mark.langsmith` and
    `LANGSMITH_TRACING=true`. Detect this early so the entire suite is skipped
    with a clear message instead of failing one-by-one.
    """
    config.addinivalue_line(
        "markers",
        "eval_category(name): tag an eval test with a category for grouping and reporting",
    )
    config.addinivalue_line(
        "markers",
        "eval_tier(name): tag an eval as 'baseline' (regression gate) or 'hillclimb' (progress tracking)",
    )
    config.addinivalue_line(
        "markers",
        "repl(*allowed): declare optional REPL backends allowed for a test/module; used with --repl quickjs",
    )

    tracing_enabled = any(
        os.environ.get(var, "").lower() == "true"
        for var in (
            "LANGSMITH_TRACING_V2",
            "LANGCHAIN_TRACING_V2",
            "LANGSMITH_TRACING",
            "LANGCHAIN_TRACING",
        )
    )
    if not tracing_enabled:
        pytest.exit(
            "Aborting: LangSmith tracing is not enabled. "
            "All eval tests require LangSmith tracing. "
            "Set one of LANGSMITH_TRACING / LANGSMITH_TRACING_V2 / "
            "LANGCHAIN_TRACING_V2 to 'true' and ensure a valid "
            "LANGSMITH_API_KEY is set, then re-run.",
            returncode=1,
        )

    if not config.getoption("--model"):
        pytest.exit(
            "Aborting: --model is required. Pass an explicit model identifier, "
            "e.g. `--model claude-sonnet-4-6`.",
            returncode=1,
        )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--model",
        action="store",
        default=None,
        help="Model to run evals against (required). E.g. --model claude-sonnet-4-6.",
    )
    parser.addoption(
        "--agent-factory",
        action="store",
        choices=tuple(HARNESSES),
        default=DEFAULT_HARNESS,
        help=(
            "Middleware harness layered on every `create_deep_agent` call made by the evals. "
            "Defined in tests/evals/harnesses.py. E.g. --agent-factory early-return."
        ),
    )
    parser.addoption(
        "--harness-subset",
        action="store",
        choices=tuple(HARNESS_SUBSETS),
        default=None,
        help=(
            "Run only the tests relevant to this harness (see HARNESS_SUBSETS in "
            "tests/evals/harnesses.py). Pass the same value for every --agent-factory "
            "being compared, `default` included. E.g. --harness-subset early-return."
        ),
    )
    parser.addoption(
        "--eval-category",
        action="append",
        default=[],
        help="Run only evals tagged with this category (repeatable). E.g. --eval-category memory --eval-category tool_use",
    )
    parser.addoption(
        "--eval-category-exclude",
        action="append",
        default=[],
        help="Skip evals tagged with this category, even when --eval-category would include them (repeatable). E.g. --eval-category-exclude memory",
    )
    parser.addoption(
        "--eval-tier",
        action="append",
        default=[],
        help="Run only evals tagged with this tier (repeatable). E.g. --eval-tier baseline --eval-tier hillclimb",
    )
    parser.addoption(
        "--openrouter-provider",
        action="store",
        default=None,
        help=(
            "Pin OpenRouter to one or more providers (comma-separated allowlist). "
            "E.g. --openrouter-provider MiniMax or --openrouter-provider MiniMax,Fireworks"
        ),
    )
    parser.addoption(
        "--openrouter-allow-fallbacks",
        action="store_true",
        default=False,
        help=(
            "Allow OpenRouter to fall back outside --openrouter-provider when the "
            "listed providers are unavailable. Default is strict (no fallbacks)."
        ),
    )
    parser.addoption(
        "--openai-reasoning-effort",
        action="store",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default=None,
        help="Apply reasoning effort to OpenAI models. E.g. --openai-reasoning-effort high",
    )
    parser.addoption(
        "--repl",
        action="store",
        choices=("quickjs",),
        default=None,
        help="Optional REPL middleware for tests marked with @pytest.mark.repl. If omitted, those tests bind their tools directly instead of routing through a REPL.",
    )


def _filter_by_marker(
    config: pytest.Config,
    items: list[pytest.Item],
    *,
    option: str,
    marker_name: str,
    exclude_option: str | None = None,
) -> None:
    """Keep items whose *marker_name* value is in the include list and not in the exclude list.

    An empty include list means "include everything"; an empty exclude list
    means "exclude nothing". When a marker value appears in both lists, the
    exclude list wins.

    Exits the test session with returncode 1 if any include or exclude value
    does not match a marker on the collected tests.

    Args:
        config: The pytest config object.
        items: Mutable list of collected test items (modified in-place).
        option: CLI include option name (e.g. `--eval-category`).
        marker_name: Pytest marker to read (e.g. `eval_category`).
        exclude_option: CLI exclude option name, if supported.
    """
    values = config.getoption(option)
    excluded = config.getoption(exclude_option) if exclude_option else []
    if not values and not excluded:
        return

    known = {m.args[0] for item in items if (m := item.get_closest_marker(marker_name)) and m.args}
    unknown = set(values) - known
    unknown_excluded = set(excluded) - known
    if unknown or unknown_excluded:
        parts = []
        if unknown:
            parts.append(f"Unknown {option} values: {sorted(unknown)}")
        if unknown_excluded:
            parts.append(f"Unknown {exclude_option} values: {sorted(unknown_excluded)}")
        msg = f"{'; '.join(parts)}. Known values in collected tests: {sorted(known)}"
        pytest.exit(msg, returncode=1)

    selected: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        marker = item.get_closest_marker(marker_name)
        marker_value = marker.args[0] if marker and marker.args else None
        included = not values or marker_value in values
        is_excluded = marker_value in excluded
        if included and not is_excluded:
            selected.append(item)
        else:
            deselected.append(item)
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def _subset_key(item: pytest.Item) -> str:
    """Identify a test as `<module file>::<test function>`, parametrization dropped."""
    name = getattr(item, "originalname", None) or item.name
    return f"{item.path.name}::{name}"


def _filter_by_harness_subset(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep only the tests of the `--harness-subset` selection.

    Exits with returncode 1 if an `include` pattern matches no test of a
    collected module, so a renamed test cannot silently drop out of the
    comparison. Patterns for modules left out of the run are not checked.
    """
    name = config.getoption("--harness-subset")
    if name is None:
        return
    subset = HARNESS_SUBSETS[name]
    keys = [_subset_key(item) for item in items]
    modules = {key.split("::")[0] for key in keys}
    stale = [
        pattern
        for pattern in subset.include
        if any(fnmatchcase(module, pattern.split("::")[0]) for module in modules)
        and not any(fnmatchcase(key, pattern) for key in keys)
    ]
    if stale:
        msg = f"--harness-subset {name}: include patterns match no collected test: {stale}"
        pytest.exit(msg, returncode=1)
    selected = [item for item, key in zip(items, keys, strict=True) if subset.matches(key)]
    deselected = [item for item, key in zip(items, keys, strict=True) if not subset.matches(key)]
    items[:] = selected
    config.hook.pytest_deselected(items=deselected)


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _filter_by_harness_subset(config, items)
    _filter_by_marker(
        config,
        items,
        option="--eval-category",
        marker_name="eval_category",
        exclude_option="--eval-category-exclude",
    )
    _filter_by_marker(config, items, option="--eval-tier", marker_name="eval_tier")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "model_name" not in metafunc.fixturenames:
        return

    model_name = metafunc.config.getoption("--model")
    metafunc.parametrize("model_name", [model_name])


@pytest.fixture
def model_name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


ReplName = Literal["quickjs"]


@pytest.fixture
def repl_name(request: pytest.FixtureRequest) -> ReplName | None:
    marker = request.node.get_closest_marker("repl")
    selected = request.config.getoption("--repl")
    if selected is None:
        return None
    if marker is None or not marker.args:
        pytest.skip("--repl was provided but this test is not marked with @pytest.mark.repl(...)")
    allowed = tuple(str(arg) for arg in marker.args)
    if selected not in allowed:
        pytest.skip(
            f"--repl={selected} is not supported for this test; allowed values: {', '.join(allowed)}"
        )
    return selected


@pytest.fixture(autouse=True)
def agent_harness(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Swap `create_deep_agent` for the selected harness in every eval module.

    Test modules bind `create_deep_agent` at import time
    (`from deepagents import create_deep_agent`), so patching `deepagents`
    itself would not reach them. Instead, every already-imported eval module
    whose `create_deep_agent` is still the SDK original gets the wrapped
    factory; `monkeypatch` restores the original after each test. Helper
    modules such as `external_benchmarks` are covered the same way.

    The default harness patches nothing, so the baseline is the untouched SDK.
    """
    name = request.config.getoption("--agent-factory")
    if name == DEFAULT_HARNESS:
        return name
    factory = make_agent_factory(HARNESSES[name])
    for module in list(sys.modules.values()):
        module_name = getattr(module, "__name__", "")
        if not module_name.startswith("tests.evals"):
            continue
        if getattr(module, "create_deep_agent", None) is deepagents.create_deep_agent:
            monkeypatch.setattr(module, "create_deep_agent", factory)
    return name


@pytest.fixture(scope="session")
def langsmith_experiment_metadata(request: pytest.FixtureRequest) -> dict[str, Any]:
    return {
        "model": request.config.getoption("--model"),
        "agent_factory": request.config.getoption("--agent-factory"),
        "harness_subset": request.config.getoption("--harness-subset"),
        "date": datetime.now(tz=UTC).strftime("%Y-%m-%d"),
        "deepagents_version": deepagents_version,
    }


@pytest.fixture
def model(model_name: str, request: pytest.FixtureRequest) -> BaseChatModel:
    kwargs: dict[str, Any] = {}
    provider = request.config.getoption("--openrouter-provider")
    allow_fallbacks = bool(request.config.getoption("--openrouter-allow-fallbacks"))
    if provider:
        if not model_name.startswith("openrouter:"):
            msg = "--openrouter-provider requires an openrouter: model prefix"
            raise ValueError(msg)
        kwargs["openrouter_provider"] = {
            "only": _parse_openrouter_providers(provider),
            "allow_fallbacks": allow_fallbacks,
        }
    elif allow_fallbacks:
        msg = "--openrouter-allow-fallbacks requires --openrouter-provider"
        raise ValueError(msg)
    if model_name.startswith("openrouter:"):
        # OpenRouter SDK passes timeout=None to httpx, disabling its default
        # 5s read timeout. This causes indefinite hangs on TCP stalls.
        # See: https://github.com/OpenRouterTeam/python-sdk/issues/72
        kwargs["timeout"] = 120_000  # ms
    if model_name.startswith("openai:"):
        # Match the SDK's built-in `openai` provider profile, which sets
        # `use_responses_api=True` for all openai: models. The fixture
        # pre-builds the model so the profile layer doesn't apply
        # automatically — mirror it explicitly. Also required for
        # `reasoning_effort` + function tools, which OpenAI gates to
        # /v1/responses for gpt-5.x.
        kwargs["use_responses_api"] = True
    reasoning_effort = request.config.getoption("--openai-reasoning-effort")
    if reasoning_effort:
        if not model_name.startswith("openai:"):
            msg = "--openai-reasoning-effort requires an openai: model prefix"
            raise ValueError(msg)
        kwargs["reasoning_effort"] = reasoning_effort
    return init_chat_model(model_name, **kwargs)
