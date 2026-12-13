"""Tests for cost estimation and graph-side cumulative cost persistence."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import sqlite3
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch
from uuid import UUID, uuid4

import pytest
from deepagents.backends import StateBackend
from deepagents.middleware import SubAgentMiddleware
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.human_in_the_loop import ApproveDecision
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
    LLMResult,
)
from langchain_core.tools import BaseTool, tool
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolRuntime  # noqa: TC002  # Runtime tool injection.
from langgraph.types import Command, Overwrite

from deepagents_code import cost_tracking
from deepagents_code._fake_models import _ToolBindingFakeModel
from deepagents_code._session_stats import (
    SessionStats,
    finalize_recorded_requests,
    record_message_usage,
    record_model_usage_event,
)
from deepagents_code.cost_tracking import (
    _CONFIGURED_PROVIDER_METADATA_KEY,
    _MODEL_INVOCATION_METADATA_KEY,
    _RECORDER_VAR,
    MODEL_USAGE_EVENT_TYPE,
    SESSION_COST_EVENT_TYPE,
    SUMMARIZATION_STARTED_EVENT_TYPE,
    CostState,
    CostTrackingMiddleware,
    _ModelCallRecord,
    _SessionCostRecorder,
    _set_configured_model_metadata,
    estimate_cost,
)
from deepagents_code.model_retry import CodeModelRetryMiddleware

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
    from pathlib import Path

    from genai_prices import UpdatePrices
    from genai_prices.types import Provider
    from langchain_core.callbacks import (
        AsyncCallbackManagerForLLMRun,
        CallbackManagerForLLMRun,
    )
    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime
    from starlette.applications import Starlette

KNOWN_MODEL = "claude-sonnet-4-5"
KNOWN_PROVIDER = "anthropic"
THREAD_ID = "thread-under-test"

_OVERRIDE_MODEL = "dcode-override-test-model"
"""Model only the override fixtures catalog; absent from genai-prices itself."""

_OVERRIDE_USER_MODEL = "dcode-override-user-model"
"""Model only the user-file fixture catalogs."""

_OVERRIDE_CONFLICT_MODEL = "dcode-override-conflict-model"
"""Model both override fixtures catalog, at deliberately different rates."""

_OVERRIDE_BUNDLED_MODEL = "dcode-override-bundled-model"
"""Model only the bundled fixture when a user provider is also present."""


@pytest.fixture(autouse=True)
def recorder() -> Iterator[_SessionCostRecorder]:
    """Give each test its own recorder.

    The production recorder is process-wide, and LangChain's configure hook
    attaches whatever the context variable holds, so setting a fresh instance
    isolates both the collecting and the draining side of a test.
    """
    isolated = _SessionCostRecorder()
    token = _RECORDER_VAR.set(isolated)
    try:
        yield isolated
    finally:
        _RECORDER_VAR.reset(token)


def _usage(
    input_tokens: int = 1_000,
    output_tokens: int = 100,
    *,
    cache_read: int = 0,
    cache_write: int = 0,
) -> dict[str, Any]:
    """Build LangChain usage metadata for a completed request."""
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if cache_read or cache_write:
        usage["input_token_details"] = {
            "cache_read": cache_read,
            "cache_creation": cache_write,
        }
    return usage


def _message(
    usage: dict[str, Any] | None,
    *,
    model: str = KNOWN_MODEL,
    provider: str = KNOWN_PROVIDER,
    message_id: str | None = "response-1",
) -> AIMessage:
    """Build an AI message carrying model and usage metadata."""
    return AIMessage(
        content="response",
        id=message_id,
        usage_metadata=usage,  # ty: ignore[invalid-argument-type]
        response_metadata={"model_name": model, "model_provider": provider},
    )


def _runtime(
    *,
    thread_id: str | None = None,
    checkpoint_ns: str = "",
    events: list[dict[str, Any]] | None = None,
) -> Runtime[Any]:
    """Build the runtime shape required by the middleware hooks.

    Args:
        thread_id: Thread the run belongs to, or `None` for an unthreaded run
            whose recorded calls cannot be drained.
        checkpoint_ns: Namespace of the middleware node being executed.
        events: List that collects emitted custom-stream events, when given.
    """
    return cast(
        "Runtime[Any]",
        SimpleNamespace(
            context=None,
            execution_info=SimpleNamespace(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
            ),
            stream_writer=events.append if events is not None else None,
        ),
    )


def _record(
    *,
    message_id: str | None = "response-1",
    model: str = KNOWN_MODEL,
    provider: str = KNOWN_PROVIDER,
    usage: dict[str, Any] | None = None,
    scope: str = "",
) -> _ModelCallRecord:
    """Build a recorded completed model request."""
    return _ModelCallRecord(
        message_id=message_id,
        usage_metadata=usage if usage is not None else _usage(),
        model_name=model,
        provider=provider,
        scope=scope,
    )


def _collect(
    recorder: _SessionCostRecorder,
    record: _ModelCallRecord,
    *,
    thread_id: str = THREAD_ID,
    configured_provider: str = "",
    checkpoint_ns: str = "",
) -> None:
    """Put one already-built record into a recorder's pending queue."""
    run_id = uuid4()
    metadata = {"thread_id": thread_id}
    if configured_provider:
        metadata[_CONFIGURED_PROVIDER_METADATA_KEY] = configured_provider
    if checkpoint_ns:
        metadata["langgraph_checkpoint_ns"] = checkpoint_ns
    recorder.on_chat_model_start(
        {},
        [],
        run_id=run_id,
        metadata=metadata,
    )
    recorder.on_llm_end(
        LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=_message(
                            dict(record.usage_metadata),
                            model=record.model_name,
                            provider=record.provider,
                            message_id=record.message_id,
                        )
                    )
                ]
            ]
        ),
        run_id=run_id,
    )


def _subagent_command(result: dict[str, Any], runtime: ToolRuntime) -> Command[Any]:
    """Return a subagent result while preserving its parent cost transfers."""
    return Command(
        update={
            "_session_cost_transfers": result.get("_session_cost_transfers", {}),
            "messages": [
                ToolMessage(
                    result["messages"][-1].text,
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


class TestEstimateCost:
    """Tests for the shared `genai-prices` adapter."""

    @pytest.mark.parametrize("details_reported", [False, True])
    def test_category_cost_completeness_requires_usage_details(
        self, details_reported: bool
    ) -> None:
        usage = _usage()
        if details_reported:
            usage["input_token_details"] = {}
            usage["output_token_details"] = {}
        estimate = cost_tracking._estimate_cost(usage, KNOWN_MODEL, KNOWN_PROVIDER)
        assert estimate is not None
        breakdown = cost_tracking._breakdown_for_estimate(estimate)

        detailed_usage = _usage(cache_read=200, cache_write=100)
        detailed_usage["output_token_details"] = {"reasoning": 50}
        detailed_estimate = cost_tracking._estimate_cost(
            detailed_usage, KNOWN_MODEL, KNOWN_PROVIDER
        )
        assert detailed_estimate is not None
        detailed_breakdown = cost_tracking._breakdown_for_estimate(detailed_estimate)
        merged = cost_tracking._merge_cost_breakdowns(breakdown, detailed_breakdown)

        for category in ("cache_read", "cache_creation", "reasoning"):
            cost = getattr(estimate, f"{category}_cost_usd")
            if details_reported:
                assert cost == pytest.approx(0.0)
            else:
                assert cost is None
            assert dict(breakdown)[f"{category}_cost_complete"] is details_reported
            assert dict(merged)[f"{category}_cost_complete"] is details_reported
            assert dict(merged)[f"{category}_tokens_complete"] is details_reported
            assert dict(merged)[f"{category}_cost_usd"] == pytest.approx(
                dict(detailed_breakdown)[f"{category}_cost_usd"]
            )


def _override_catalog(
    models: list[dict[str, Any]],
    *,
    provider_id: str = "dcode-test",
    model_match: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build a one-provider override catalog in upstream's raw schema.

    Args:
        models: Raw model entries the provider carries.
        provider_id: Provider id, so a fixture can build two providers.
        model_match: Provider-level `model_match` claim. Omitted by default
            because inference would otherwise claim every unpriced model for
            this provider; leaving it out narrows most fixtures to the
            provider-id and full-sweep paths.
    """
    provider: dict[str, Any] = {
        "id": provider_id,
        "name": f"{provider_id} overrides",
        "api_pattern": f"https://api\\.{provider_id}\\.invalid",
        "models": models,
    }
    if model_match is not None:
        provider["model_match"] = model_match
    return [provider]


def _override_model(
    model_id: str,
    prices: dict[str, float],
    *,
    match_prefix: str | None = None,
) -> dict[str, Any]:
    """Build one override model entry, exact- or prefix-matched."""
    match = {"starts_with": match_prefix} if match_prefix else {"equals": model_id}
    return {"id": model_id, "match": match, "prices": prices}


class TestPriceOverrides:
    """Local pricing catalogs consulted after a primary `LookupError`."""

    @pytest.mark.parametrize("reasoning_rate", [None, 20.0, 0.0])
    def test_reasoning_cost_preserves_explicit_override_rates(
        self, monkeypatch: pytest.MonkeyPatch, reasoning_rate: float | None
    ) -> None:
        prices = {"input_mtok": 2.0, "output_mtok": 10.0}
        if reasoning_rate is not None:
            prices["output_reasoning_mtok"] = reasoning_rate
        self._install_built_ins(monkeypatch, [_override_model(_OVERRIDE_MODEL, prices)])
        usage = _usage(output_tokens=1_000)
        usage["output_token_details"] = {"reasoning": 500}

        estimate = cost_tracking._estimate_cost(usage, _OVERRIDE_MODEL, "dcode-test")

        assert estimate is not None
        expected = 500 * (10 if reasoning_rate is None else reasoning_rate) / 1_000_000
        assert estimate.reasoning_cost_usd == pytest.approx(expected)
        assert estimate.output_cost_usd == pytest.approx(0.005 + expected)
        assert estimate.total_cost_usd == pytest.approx(0.007 + expected)

    @pytest.mark.parametrize(
        ("input_tokens", "reasoning_cost"), [(1_000, 0.005), (3_000, 0.01)]
    )
    def test_inherited_reasoning_cost_uses_parent_pricing_tier(
        self, monkeypatch: pytest.MonkeyPatch, input_tokens: int, reasoning_cost: float
    ) -> None:
        model = _override_model(_OVERRIDE_MODEL, {"input_mtok": 2.0})
        model["prices"]["output_mtok"] = {
            "base": 10.0,
            "tiers": [{"start": 2_000, "price": 20.0}],
        }
        self._install_built_ins(monkeypatch, [model])
        usage = _usage(input_tokens=input_tokens, output_tokens=1_000)
        usage["output_token_details"] = {"reasoning": 500}

        estimate = cost_tracking._estimate_cost(usage, _OVERRIDE_MODEL, "dcode-test")

        assert estimate is not None
        assert estimate.reasoning_cost_usd == pytest.approx(reasoning_cost)
        assert estimate.output_cost_usd == pytest.approx(reasoning_cost * 2)

    def test_inherited_cache_cost_preserves_explicit_rates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_built_ins(
            monkeypatch,
            [
                _override_model(
                    _OVERRIDE_MODEL,
                    {
                        "input_mtok": 2.0,
                        "output_mtok": 10.0,
                        "cache_write_mtok": 3.0,
                        "cache_write_1h_mtok": 4.0,
                    },
                )
            ],
        )
        usage = _usage()
        usage["input_token_details"] = {
            "cache_read": 100,
            "ephemeral_5m_input_tokens": 200,
            "ephemeral_1h_input_tokens": 300,
        }

        estimate = cost_tracking._estimate_cost(usage, _OVERRIDE_MODEL, "dcode-test")

        assert estimate is not None
        assert estimate.cache_read_cost_usd == pytest.approx(0.0002)
        assert estimate.cache_creation_cost_usd == pytest.approx(0.0018)
        assert estimate.input_cost_usd == pytest.approx(0.0028)

    def _install_raw_built_ins(
        self, monkeypatch: pytest.MonkeyPatch, raw: list[dict[str, Any]]
    ) -> None:
        """Point the built-in resource read at an arbitrary raw catalog.

        The loader reads a real package resource, which cannot be swapped
        cleanly per test, so its small read helper is what gets patched. The
        user-source call delegates to the real helper so tests can combine
        fixture built-ins with an on-disk user file.
        """
        real_read = cost_tracking._read_override_source

        def read(path: Path | None) -> tuple[list[Any] | None, bool]:
            return (raw, False) if path is None else real_read(path)

        monkeypatch.setattr(cost_tracking, "_read_override_source", read)

    def _install_built_ins(
        self,
        monkeypatch: pytest.MonkeyPatch,
        models: list[dict[str, Any]],
        *,
        model_match: dict[str, Any] | None = None,
    ) -> None:
        """Point the built-in resource read at a one-provider fixture catalog."""
        self._install_raw_built_ins(
            monkeypatch, _override_catalog(models, model_match=model_match)
        )

    def _install_user_file(self, tmp_path: Path, models: list[dict[str, Any]]) -> None:
        """Drop a user `prices.json` into the isolated config directory."""
        (tmp_path / "prices.json").write_text(
            json.dumps(_override_catalog(models)), encoding="utf-8"
        )

    def test_an_override_stops_being_consulted_once_upstream_covers_the_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A built-in entry goes inert on its own once upstream ships the model.

        That is what makes the maintenance policy in `bundled_prices.README.md`
        cheap: removal is bookkeeping, not a migration. The interesting case is
        not a statically covered model but a catalog that gains coverage *after*
        an override already priced the model -- which is what an hourly
        auto-update does.
        """
        import genai_prices.data_snapshot
        from genai_prices.types import _providers_from_raw

        self._install_built_ins(
            monkeypatch,
            [
                _override_model(
                    _OVERRIDE_MODEL, {"input_mtok": 100.0, "output_mtok": 100.0}
                )
            ],
        )

        assert estimate_cost(_usage(), _OVERRIDE_MODEL, "dcode-test") == pytest.approx(
            (1_000 * 100.0 + 100 * 100.0) / 1_000_000
        )

        # Upstream now prices the model, at rates nothing else in this test uses.
        genai_prices.data_snapshot.set_custom_snapshot(
            genai_prices.data_snapshot.DataSnapshot(
                providers=_providers_from_raw(
                    _override_catalog(
                        [
                            _override_model(
                                _OVERRIDE_MODEL, {"input_mtok": 1.0, "output_mtok": 2.0}
                            )
                        ]
                    )
                ),
                from_auto_update=True,
            )
        )
        try:
            after = estimate_cost(_usage(), _OVERRIDE_MODEL, "dcode-test")
        finally:
            genai_prices.data_snapshot.set_custom_snapshot(None)

        assert after == pytest.approx((1_000 * 1.0 + 100 * 2.0) / 1_000_000)

    def test_a_vanished_upstream_parser_is_reported_at_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The private-name dependency must not fail silently at DEBUG.

        The pin spans every `0.1.x` patch, so `_providers_from_raw` can move on a
        lockfile refresh alone -- and the visible symptom is that the models this
        catalog exists to price revert to no cost at all, so it has to be louder
        than `_override_price`'s handler.
        """
        import genai_prices.types

        # Deleting the attribute is what a rename looks like to a `from ...
        # import` -- and unlike patching `__import__`, it cannot disturb the
        # primary pricing path's own imports.
        monkeypatch.delattr(genai_prices.types, "_providers_from_raw")

        with caplog.at_level(logging.WARNING, logger="deepagents_code.cost_tracking"):
            assert estimate_cost(_usage(), _OVERRIDE_MODEL, "dcode-test") is None
            assert estimate_cost(_usage(), _OVERRIDE_MODEL, "dcode-test") is None

        # Count the message, not the name: `exc_info` repeats the name in the
        # traceback it attaches.
        assert caplog.text.count("genai-prices no longer provides") == 1
        assert "genai_prices.types._providers_from_raw" in caplog.text

    def test_the_override_build_is_serialized_and_runs_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Concurrent unpriced requests must not each parse both catalogs.

        `estimate_cost` runs inline on the event loop and from the executor
        threads that price drained records, so this really is concurrent.
        """
        self._install_built_ins(
            monkeypatch,
            [_override_model(_OVERRIDE_MODEL, {"input_mtok": 1.0, "output_mtok": 2.0})],
        )
        patched_read = cost_tracking._read_override_source
        builds = 0
        lock = threading.Lock()

        def counted(path: Path | None) -> tuple[list[Any] | None, bool]:
            if path is None:
                with lock:
                    nonlocal builds
                    builds += 1
            return patched_read(path)

        monkeypatch.setattr(cost_tracking, "_read_override_source", counted)
        barrier = threading.Barrier(4)

        def price() -> float | None:
            barrier.wait()
            return estimate_cost(_usage(), _OVERRIDE_MODEL, "dcode-test")

        with ThreadPoolExecutor(max_workers=4) as pool:
            costs = [
                future.result() for future in [pool.submit(price) for _ in range(4)]
            ]

        assert builds == 1
        assert all(cost == pytest.approx(costs[0]) for cost in costs)
        assert costs[0] is not None


class TestPriceUpdater:
    """Process-wide background refresh of the genai-prices catalog."""

    @pytest.fixture(autouse=True)
    def _reset_updater_guard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Isolate the process-wide updater state between tests.

        `DEEPAGENTS_CODE_OFFLINE` is cleared because the suite-wide
        `_skip_managed_tool_downloads` fixture sets it, and it now suppresses
        this updater too -- leaving it set would make every test here pass
        vacuously. The test that covers the offline gate sets it back.
        """
        from deepagents_code._env_vars import OFFLINE

        monkeypatch.delenv(OFFLINE, raising=False)
        monkeypatch.setattr(cost_tracking, "_PRICE_UPDATER_ATTEMPTED", False)
        monkeypatch.setattr(cost_tracking, "_PRICE_UPDATER", None)
        monkeypatch.setattr(cost_tracking, "_PRICING_WARMUP", None)
        monkeypatch.setattr(cost_tracking, "_TRUNCATED_CATALOG_REPORTED", False)
        # The opt-out gate reads the user's real `config.toml` unless the
        # read is stubbed, so a local `[update].prices_auto_update = false`
        # would silently disable the updater under test.
        monkeypatch.setattr("deepagents_code.config_manifest.load_config_toml", dict)

    def _patch_updater(
        self, monkeypatch: pytest.MonkeyPatch, instance: MagicMock
    ) -> MagicMock:
        """Bind `_build_price_updater` to a factory returning *instance*.

        The factory rather than `genai_prices.UpdatePrices` is patched because
        `_build_price_updater` subclasses whatever it is handed, which a
        `MagicMock` cannot stand in for. Callers pass an autospec instance so
        `start(wait=False)` is checked against the real signature.
        """
        factory = MagicMock(return_value=instance)
        monkeypatch.setattr(cost_tracking, "_build_price_updater", factory)
        return factory

    @staticmethod
    def _enable_auto_update(monkeypatch: pytest.MonkeyPatch) -> None:
        """Clear the conftest opt-out so the updater under test may start."""
        from deepagents_code._env_vars import PRICES_AUTO_UPDATE

        monkeypatch.delenv(PRICES_AUTO_UPDATE, raising=False)

    @staticmethod
    def _autospec_updater() -> MagicMock:
        """An `UpdatePrices` stand-in that enforces the real method signatures.

        Returns:
            An autospec instance whose `start` rejects a call the real class
                would reject.
        """
        from genai_prices import UpdatePrices

        return create_autospec(UpdatePrices, instance=True)

    @staticmethod
    def _stub_calc_price(monkeypatch: pytest.MonkeyPatch) -> None:
        """Price every request at $0.01 without touching the catalog."""
        import genai_prices

        monkeypatch.setattr(
            genai_prices,
            "calc_price",
            lambda *_args, **_kwargs: SimpleNamespace(total_price=0.01),
        )

    def test_env_var_overrides_toml_opt_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A truthy env var wins over a persisted TOML opt-out."""
        from deepagents_code._env_vars import PRICES_AUTO_UPDATE

        monkeypatch.setenv(PRICES_AUTO_UPDATE, "1")
        monkeypatch.setattr(
            "deepagents_code.config_manifest.load_config_toml",
            lambda: {"update": {"prices_auto_update": False}},
        )
        factory = self._patch_updater(monkeypatch, self._autospec_updater())
        self._stub_calc_price(monkeypatch)

        assert estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER) is not None

        factory.assert_called_once()

    def test_turn_start_starts_updater_before_any_pricing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The refresh starts when a turn begins, not on its first priced reply."""
        self._enable_auto_update(monkeypatch)
        instance = self._autospec_updater()
        factory = self._patch_updater(monkeypatch, instance)
        middleware = CostTrackingMiddleware()

        for _ in range(2):
            assert middleware.before_agent(MagicMock(), MagicMock()) is None
            warmup = cost_tracking._PRICING_WARMUP
            assert warmup is not None
            warmup.join(timeout=10)

        factory.assert_called_once()
        instance.start.assert_called_once_with(wait=False)


class TestPriceCatalogGuard:
    """`_build_price_updater` gating on what a fetch is allowed to install."""

    @pytest.fixture(autouse=True)
    def _reset_report_latch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cost_tracking, "_TRUNCATED_CATALOG_REPORTED", False)

    @staticmethod
    def _guarded_updater(
        monkeypatch: pytest.MonkeyPatch, fetched: int | None
    ) -> tuple[UpdatePrices, int]:
        """Build the real guarded updater over a fetch returning *fetched* providers.

        `fetched=None` stands in for the `None` snapshot that
        `UpdatePrices.fetch` is typed to allow.

        Returns:
            The guarded instance and the bundled provider count it is judged
                against.
        """
        from genai_prices import UpdatePrices
        from genai_prices.data import providers as bundled

        snapshot = (
            None if fetched is None else SimpleNamespace(providers=[object()] * fetched)
        )
        monkeypatch.setattr(UpdatePrices, "fetch", lambda _self: snapshot)
        return cost_tracking._build_price_updater(UpdatePrices), len(bundled)


class TestCostTrackingMiddleware:
    """Tests for cumulative cost writes on the model checkpoint path."""

    @pytest.mark.parametrize("path", ["message", "recorder", "operation"])
    @pytest.mark.parametrize("provider", ["openai", "ollama", "openai_codex"])
    def test_unpriced_requests_retain_reported_tokens(
        self, recorder: _SessionCostRecorder, path: str, provider: str
    ) -> None:
        usage = _usage(cache_read=200, cache_write=100)
        usage["output_token_details"] = {"reasoning": 50}
        model = "uncatalogued-test-model"
        if path != "message":
            _collect(recorder, _record(model=model, provider=provider, usage=usage))
        state: CostState = {
            "messages": (
                [_message(usage, model=model, provider=provider)]
                if path == "message"
                else []
            ),
        }
        events: list[dict[str, Any]] = []

        result = (
            cost_tracking.prepare_operation_cost(state, THREAD_ID).update
            if path == "operation"
            else CostTrackingMiddleware().after_model(
                state, _runtime(thread_id=THREAD_ID, events=events)
            )
        )

        assert result is not None
        breakdown = result["_session_cost_breakdown"]
        assert breakdown["request_count"] == 1
        assert breakdown["priced_request_count"] == 0
        for category, count in (
            ("input", 1_000),
            ("output", 100),
            ("cache_read", 200),
            ("cache_creation", 100),
            ("reasoning", 50),
        ):
            assert breakdown[f"{category}_tokens"] == count
            assert breakdown[f"{category}_tokens_complete"] is True
            assert breakdown[f"{category}_cost_complete"] is False
        assert breakdown["total_cost_usd"] == 0
        if path != "operation":
            assert events[0]["breakdown"] == breakdown

    @pytest.mark.parametrize("details_reported", [False, True])
    def test_unpriced_usage_distinguishes_missing_details_from_zero(
        self, details_reported: bool
    ) -> None:
        usage = _usage()
        if details_reported:
            usage["input_token_details"] = {}
            usage["output_token_details"] = {}
        result = CostTrackingMiddleware().after_model(
            {"messages": [_message(usage, provider="openai_codex")]}, _runtime()
        )
        assert result is not None
        breakdown = result["_session_cost_breakdown"]
        for category in ("cache_read", "cache_creation", "reasoning"):
            assert breakdown[f"{category}_tokens"] == 0
            assert breakdown[f"{category}_tokens_complete"] is details_reported

    @pytest.mark.parametrize(
        ("provider", "output"), [("ollama", 100), ("perplexity", 300)]
    )
    def test_unpriced_usage_normalizes_cache_and_reasoning_counts(
        self, provider: str, output: int
    ) -> None:
        usage = _usage(cache_read=900)
        usage["input_token_details"].update(
            ephemeral_5m_input_tokens=80, ephemeral_1h_input_tokens=80
        )
        usage["output_token_details"] = {"reasoning": 200}
        result = CostTrackingMiddleware().after_model(
            {"messages": [_message(usage, model="uncatalogued", provider=provider)]},
            _runtime(),
        )
        assert result is not None
        breakdown = result["_session_cost_breakdown"]
        assert breakdown["cache_read_tokens"] == 900
        assert breakdown["cache_creation_tokens"] == 100
        assert breakdown["output_tokens"] == output
        assert breakdown["reasoning_tokens"] == min(output, 200)

    def test_prepared_operation_cost_can_commit_or_rollback(
        self,
        recorder: _SessionCostRecorder,
    ) -> None:
        """Operation pricing is additive and restores records after failure."""
        _collect(
            recorder,
            _record(message_id="offload-summary"),
            checkpoint_ns="dcode_offload:operation-1",
        )
        state = cast(
            "CostState",
            {
                "messages": [],
                "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
            },
        )

        prepared = cost_tracking.prepare_operation_cost(state, THREAD_ID)
        one_call = estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER)

        assert one_call is not None
        assert prepared.update["_session_cost_usd"] == pytest.approx(one_call)
        assert prepared.update["_session_cost_breakdown"]["request_count"] == 1
        assert recorder.drain(THREAD_ID) == []

        prepared.rollback()
        retried = cost_tracking.prepare_operation_cost(state, THREAD_ID)
        assert retried.update["_session_cost_usd"] == pytest.approx(one_call)
        assert retried.update["_session_cost_breakdown"]["request_count"] == 1

    @pytest.mark.parametrize("saved_breakdown", [None, {}, {"version": 999}])
    @pytest.mark.parametrize("saved_cost", [0.0, 1.25])
    def test_prepared_operation_preserves_legacy_history_gap(
        self,
        recorder: _SessionCostRecorder,
        saved_breakdown: object,
        saved_cost: float,
    ) -> None:
        """The first post-upgrade offload must not erase missing historical detail."""
        _collect(
            recorder,
            _record(message_id="offload-summary"),
            checkpoint_ns="dcode_offload:operation-1",
        )
        state = cast(
            "CostState",
            {
                "messages": [_message(_usage(), provider="ollama")],
                "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
                "_session_cost_usd": saved_cost,
                "_session_cost_breakdown": saved_breakdown,
            },
        )

        prepared = cost_tracking.prepare_operation_cost(state, THREAD_ID)

        assert (
            prepared.update["_session_cost_breakdown"]["historical_complete"] is False
        )

    @pytest.mark.parametrize("saved_breakdown", [None, {}, {"version": 999}])
    @pytest.mark.parametrize("saved_cost", [0.0, 1.25])
    def test_new_request_preserves_legacy_history_gap(
        self, saved_breakdown: object, saved_cost: float
    ) -> None:
        """Checkpoint and stream retain the gap after an old thread continues."""
        state = cast(
            "CostState",
            {
                "messages": [
                    _message(_usage(), provider="openai_codex", message_id="old"),
                    _message(_usage(), message_id="new-request"),
                ],
                "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
                "_session_cost_usd": saved_cost,
                "_session_cost_breakdown": saved_breakdown,
            },
        )
        events: list[dict[str, Any]] = []

        result = CostTrackingMiddleware().after_model(
            state, _runtime(thread_id=THREAD_ID, events=events)
        )

        assert result is not None
        assert result["_session_cost_breakdown"]["historical_complete"] is False
        assert events[0]["breakdown"]["historical_complete"] is False
        assert events[0]["total"] == pytest.approx(
            saved_cost + result["_session_cost_usd"]
        )
        state["_session_cost_breakdown"] = result["_session_cost_breakdown"]
        state["messages"].append(_message(_usage(), message_id="later-request"))
        later = CostTrackingMiddleware().after_model(
            state, _runtime(thread_id=THREAD_ID, events=events)
        )
        assert later is not None
        assert events[-1]["breakdown"]["historical_complete"] is False
        assert events[-1]["breakdown"]["request_count"] == 2

    @pytest.mark.parametrize("path", ["message", "recorder", "operation"])
    def test_first_request_has_complete_history(
        self, recorder: _SessionCostRecorder, path: str
    ) -> None:
        if path != "message":
            _collect(recorder, _record())
        state: CostState = {
            "messages": [] if path == "operation" else [_message(_usage())],
            "_session_cost_usd": 0.0,
        }
        events: list[dict[str, Any]] = []
        if path == "operation":
            prepared = cost_tracking.prepare_operation_cost(state, THREAD_ID)
            result = prepared.update
            prepared.commit()
        else:
            result = CostTrackingMiddleware().after_model(
                state, _runtime(thread_id=THREAD_ID, events=events)
            )
            assert events[0]["breakdown"]["historical_complete"] is True

        assert result is not None
        assert result["_session_cost_breakdown"]["historical_complete"] is True
        assert result["_session_cost_breakdown"]["request_count"] == 1
        state["_session_cost_breakdown"] = result["_session_cost_breakdown"]
        state["messages"].append(_message(_usage(), message_id="later-request"))
        later = CostTrackingMiddleware().after_model(
            state, _runtime(thread_id=THREAD_ID, events=events)
        )
        assert later is not None
        assert events[-1]["breakdown"]["historical_complete"] is True
        assert events[-1]["breakdown"]["request_count"] == 2

    def test_committed_prepare_does_not_restore_records(
        self,
        recorder: _SessionCostRecorder,
    ) -> None:
        """A committed prepare keeps its records drained.

        Restoring them would let the next drain price the same spend a second
        time, so `commit` must settle the instance without touching the
        recorder.
        """
        _collect(
            recorder,
            _record(message_id="offload-summary"),
            checkpoint_ns="dcode_offload:operation-1",
        )
        state = cast(
            "CostState",
            {"messages": [], "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}"},
        )

        prepared = cost_tracking.prepare_operation_cost(state, THREAD_ID)
        prepared.commit()
        prepared.rollback()

        assert cost_tracking.prepare_operation_cost(state, THREAD_ID).update == {}

    def test_abandoned_prepare_warns_that_spend_was_lost(
        self,
        recorder: _SessionCostRecorder,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An unsettled prepare must not disappear silently.

        The drain is destructive, so a prepare that is neither committed nor
        rolled back deletes its spend from the thread's lifetime total. That was
        the one settlement outcome with no observable trace.
        """
        _collect(
            recorder,
            _record(message_id="offload-summary"),
            checkpoint_ns="dcode_offload:operation-1",
        )
        state = cast(
            "CostState",
            {"messages": [], "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}"},
        )

        prepared = cost_tracking.prepare_operation_cost(state, THREAD_ID)
        with caplog.at_level(logging.WARNING):
            del prepared
            gc.collect()

        assert "abandoned without commit or rollback" in caplog.text

    def test_unpriceable_record_leaves_the_message_to_state_pricing(
        self, recorder: _SessionCostRecorder
    ) -> None:
        """A record the recorder could not price must not block the fallback."""
        _collect(
            recorder,
            _record(message_id="response-1", model="", provider=""),
        )
        middleware = CostTrackingMiddleware()
        state: CostState = {
            "messages": [
                AIMessage(
                    content="response",
                    id="response-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                )
            ],
            "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
        }

        result = middleware.after_model(state, _runtime(thread_id=THREAD_ID))

        assert result is not None
        assert result["_session_cost_usd"] == pytest.approx(
            estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER)
        )

    def test_unpriceable_main_with_priced_side_counts_each_request_once(
        self,
        recorder: _SessionCostRecorder,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """State fallback replaces an unpriceable matching recorder contribution."""
        _collect(
            recorder,
            _record(message_id="side", model=KNOWN_MODEL),
        )
        _collect(
            recorder,
            _record(message_id="main", model="missing-model"),
        )
        real_request_estimate = cost_tracking._request_estimate

        def request_estimate(
            usage_metadata: dict[str, Any] | None,
            model_name: str,
            provider: str = "",
        ) -> object:
            if model_name == "missing-model":
                return None
            return real_request_estimate(usage_metadata, model_name, provider)

        monkeypatch.setattr(cost_tracking, "_request_estimate", request_estimate)
        state: CostState = {
            "messages": [_message(_usage(), message_id="main")],
            "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
        }

        result = CostTrackingMiddleware().after_model(
            state, _runtime(thread_id=THREAD_ID)
        )

        assert result is not None
        assert result["_session_cost_breakdown"]["request_count"] == 2
        assert result["_session_cost_breakdown"]["priced_request_count"] == 2
        assert result["_session_cost_breakdown"]["by_model_usd"] == pytest.approx(
            {f"{KNOWN_PROVIDER}:{KNOWN_MODEL}": result["_session_cost_usd"]}
        )

    def test_zero_cost_breakdown_is_persisted_and_emitted(
        self,
        recorder: _SessionCostRecorder,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Free requests keep tokens and request counts despite a zero USD delta."""
        _collect(recorder, _record(message_id="free"))
        estimate = cost_tracking._estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER)
        assert estimate is not None
        monkeypatch.setattr(
            cost_tracking,
            "_request_estimate",
            lambda *_args: replace(
                estimate,
                total_cost_usd=0.0,
                input_cost_usd=0.0,
                output_cost_usd=0.0,
            ),
        )
        events: list[dict[str, Any]] = []

        result = CostTrackingMiddleware().after_model(
            cast("CostState", {"messages": [_message(_usage(), message_id="free")]}),
            _runtime(thread_id=THREAD_ID, events=events),
        )

        assert result is not None
        assert "_session_cost_usd" not in result
        assert result["_session_cost_breakdown"]["request_count"] == 1
        assert events[0]["total"] == pytest.approx(0.0)
        assert events[0]["breakdown"]["request_count"] == 1
        assert events[0]["breakdown"]["by_model_usd"] == {
            f"{KNOWN_PROVIDER}:{KNOWN_MODEL}": 0.0
        }

    def test_nested_zero_cost_breakdown_transfers_to_parent(
        self,
        recorder: _SessionCostRecorder,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Nested free requests transfer structured detail without positive cost."""
        _collect(
            recorder,
            _record(message_id="free", scope="tools:a"),
            checkpoint_ns="tools:a|model:a",
        )
        monkeypatch.setattr(cost_tracking, "_request_estimate", lambda *_args: None)
        middleware = CostTrackingMiddleware(nested=True)
        runtime = _runtime(
            thread_id=THREAD_ID,
            checkpoint_ns="tools:a|CostTrackingMiddleware.after_model:a",
        )
        update = middleware.after_model(
            cast("CostState", {"messages": [_message(_usage(), message_id="free")]}),
            runtime,
        )
        assert update is not None

        transfer = middleware.after_agent(
            cast(
                "CostState",
                {
                    "messages": [],
                    "_session_cost_breakdown": update["_session_cost_breakdown"],
                },
            ),
            runtime,
        )

        assert transfer is not None
        pending = transfer["_session_cost_transfers"].value
        assert pending["tools:a"]["cost_usd"] == pytest.approx(0.0)
        assert pending["tools:a"]["breakdown"]["request_count"] == 1

    def test_nested_agent_checkpoints_and_transfers_cost(
        self, recorder: _SessionCostRecorder
    ) -> None:
        """Nested spend is durable locally before the parent receives it."""
        _collect(
            recorder,
            _record(message_id="nested-1"),
            checkpoint_ns="tools:a|1|model:a",
        )
        middleware = CostTrackingMiddleware(nested=True)
        state: CostState = {
            "messages": [_message(_usage(), message_id="nested-1")],
        }
        runtime = _runtime(
            thread_id=THREAD_ID,
            checkpoint_ns="tools:a|1|CostTrackingMiddleware.after_model:a",
        )

        update = middleware.after_model(state, runtime)

        assert update is not None
        nested_cost = update["_session_cost_usd"]
        assert nested_cost > 0
        assert recorder.drain(THREAD_ID) == []

        completed_state = cast(
            "CostState",
            {**state, **update},
        )
        transfer = middleware.after_agent(completed_state, runtime)
        assert transfer is not None

        parent_update = CostTrackingMiddleware().after_agent(
            cast(
                "CostState",
                {
                    "messages": [],
                    "_session_cost_transfers": transfer[
                        "_session_cost_transfers"
                    ].value,
                },
            ),
            _runtime(
                thread_id=THREAD_ID,
                checkpoint_ns="CostTrackingMiddleware.after_agent:root",
            ),
        )
        assert parent_update is not None
        assert parent_update["_session_cost_usd"] == pytest.approx(nested_cost)
        assert parent_update["_session_cost_breakdown"][
            "by_model_usd"
        ] == pytest.approx({f"{KNOWN_PROVIDER}:{KNOWN_MODEL}": nested_cost})

    def test_sibling_nested_agents_claim_only_their_own_records(
        self,
        recorder: _SessionCostRecorder,
    ) -> None:
        """Parallel subagents must not drain and then re-price one sibling."""
        _collect(
            recorder,
            _record(message_id="nested-a"),
            checkpoint_ns="tools:a|model:a",
        )
        _collect(
            recorder,
            _record(message_id="nested-b"),
            checkpoint_ns="tools:b|model:b",
        )
        nested = CostTrackingMiddleware(nested=True)

        first = nested.after_model(
            cast(
                "CostState",
                {"messages": [_message(_usage(), message_id="nested-a")]},
            ),
            _runtime(
                thread_id=THREAD_ID,
                checkpoint_ns="tools:a|CostTrackingMiddleware.after_model:a",
            ),
        )
        second = nested.after_model(
            cast(
                "CostState",
                {"messages": [_message(_usage(), message_id="nested-b")]},
            ),
            _runtime(
                thread_id=THREAD_ID,
                checkpoint_ns="tools:b|CostTrackingMiddleware.after_model:b",
            ),
        )

        one_call = estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER)
        assert one_call is not None
        assert first is not None
        assert second is not None
        assert first["_session_cost_usd"] == pytest.approx(one_call)
        assert second["_session_cost_usd"] == pytest.approx(one_call)
        assert first["_session_cost_breakdown"]["request_count"] == 1
        assert second["_session_cost_breakdown"]["request_count"] == 1
        assert recorder.drain(THREAD_ID) == []

    def test_nested_agent_claims_only_transfers_owned_by_its_graph(self) -> None:
        """A nested parent checkpoints child costs without stealing a cousin's."""
        state = cast(
            "CostState",
            {
                "messages": [],
                "_session_cost_transfers": {
                    "tools:parent|tools:child": {
                        "owner_scope": "tools:parent",
                        "cost_usd": 0.25,
                    },
                    "tools:other|tools:cousin": {
                        "owner_scope": "tools:other",
                        "cost_usd": 0.75,
                    },
                },
            },
        )

        update = CostTrackingMiddleware(nested=True).after_model(
            state,
            _runtime(
                thread_id=THREAD_ID,
                checkpoint_ns="tools:parent|CostTrackingMiddleware.after_model:a",
            ),
        )

        assert update is not None
        assert update["_session_cost_usd"] == pytest.approx(0.25)
        pending = update["_session_cost_transfers"]
        assert isinstance(pending, Overwrite)
        assert pending.value == {
            "tools:other|tools:cousin": {
                "owner_scope": "tools:other",
                "cost_usd": 0.75,
            }
        }

    def test_uses_persisted_model_spec_when_message_metadata_is_absent(self) -> None:
        middleware = CostTrackingMiddleware()
        message = AIMessage(
            content="response",
            usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
        )
        state: CostState = {
            "messages": [message],
            "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
        }
        result = middleware.after_model(state, _runtime())
        assert result is not None
        assert result["_session_cost_usd"] > 0

    @pytest.mark.parametrize(
        ("configured_provider", "expected_delta"),
        [
            pytest.param("azure_openai", 0.42, id="azure"),
            pytest.param("openai_codex", None, id="codex-subscription"),
        ],
    )
    def test_recorded_openai_response_uses_checkpointed_provider(
        self,
        recorder: _SessionCostRecorder,
        monkeypatch: pytest.MonkeyPatch,
        configured_provider: str,
        expected_delta: float | None,
    ) -> None:
        """Generic callback metadata must not replace the configured provider."""
        from deepagents_code import cost_tracking

        priced_providers: list[str] = []

        def price(
            usage_metadata: object,
            model_name: str,
            provider: str = "",
        ) -> float | None:
            assert usage_metadata
            assert model_name == "gpt-5.4"
            priced_providers.append(provider)
            return None if provider == "openai_codex" else 0.42

        monkeypatch.setattr(cost_tracking, "estimate_cost", price)
        _collect(
            recorder,
            _record(model="gpt-5.4", provider="openai"),
        )
        middleware = CostTrackingMiddleware()
        state: CostState = {
            "messages": [_message(_usage(), model="gpt-5.4", provider="openai")],
            "_model_spec": f"{configured_provider}:gpt-5.4",
        }

        result = middleware.after_model(state, _runtime(thread_id=THREAD_ID))

        assert priced_providers
        assert set(priced_providers) == {configured_provider}
        if expected_delta is None:
            assert result is not None
            assert "_session_cost_usd" not in result
            assert result["_session_cost_breakdown"]["request_count"] == 1
            assert result["_session_cost_breakdown"]["priced_request_count"] == 0
        else:
            assert result is not None
            assert result["_session_cost_usd"] == pytest.approx(expected_delta)

    @pytest.mark.parametrize(
        ("configured_provider", "expected_delta"),
        [
            pytest.param("azure_openai", 0.67, id="azure"),
            pytest.param("openai_codex", 0.25, id="codex-subscription"),
        ],
    )
    def test_checkpointed_provider_does_not_replace_side_request_provider(
        self,
        recorder: _SessionCostRecorder,
        monkeypatch: pytest.MonkeyPatch,
        configured_provider: str,
        expected_delta: float,
    ) -> None:
        """Only the main response inherits its provider from `_model_spec`."""
        from deepagents_code import cost_tracking

        pricing_targets: list[tuple[str, str]] = []

        def price(
            usage_metadata: object,
            model_name: str,
            provider: str = "",
        ) -> float | None:
            assert usage_metadata
            pricing_targets.append((model_name, provider))
            if provider == "anthropic":
                return 0.25
            if provider == "azure_openai":
                return 0.42
            return None

        monkeypatch.setattr(cost_tracking, "estimate_cost", price)
        _collect(
            recorder,
            _record(
                message_id="side-1",
                model=KNOWN_MODEL,
                provider=KNOWN_PROVIDER,
            ),
            configured_provider=KNOWN_PROVIDER,
        )
        _collect(
            recorder,
            _record(
                message_id="response-1",
                model="gpt-5.4",
                provider="openai",
            ),
            configured_provider=configured_provider,
        )
        middleware = CostTrackingMiddleware()
        state: CostState = {
            "messages": [_message(_usage(), model="gpt-5.4", provider="openai")],
            "_model_spec": f"{configured_provider}:gpt-5.4",
        }

        result = middleware.after_model(state, _runtime(thread_id=THREAD_ID))

        assert result is not None
        assert result["_session_cost_usd"] == pytest.approx(expected_delta)
        assert (KNOWN_MODEL, KNOWN_PROVIDER) in pricing_targets
        assert ("gpt-5.4", configured_provider) in pricing_targets


class TestSessionCostRecorder:
    """Tests for the callback handler that collects completed requests."""

    async def test_langgraph_stream_carries_invocation_id_from_first_chunk(
        self, recorder: _SessionCostRecorder
    ) -> None:
        """Guard the private LangGraph metadata bridge using real callbacks.

        No handler or metadata mocks: upstream changes to callback ordering or
        per-run metadata must fail here, even before a usage chunk arrives.
        """
        agent = create_agent(model=_ResponsesStyleStreamingModel(), tools=[])
        invocation_ids: list[str] = []
        async for message, metadata in agent.astream(
            {"messages": [HumanMessage("hello")]},
            stream_mode="messages",
            config={"configurable": {"thread_id": THREAD_ID}},
        ):
            assert isinstance(message, AIMessageChunk)
            assert isinstance(metadata, dict)
            if not invocation_ids:
                assert message.id == "resp_child"
                assert not message.usage_metadata
            # Read immediately so later metadata mutation cannot hide a late ID.
            invocation_id = metadata.get(_MODEL_INVOCATION_METADATA_KEY)
            assert isinstance(invocation_id, str), (
                "LangGraph must expose the model invocation ID on every chunk"
            )
            invocation_ids.append(invocation_id)

        assert invocation_ids
        records = recorder.drain(THREAD_ID)
        assert len(records) == 1
        assert set(invocation_ids) == {records[0].invocation_id}

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_batched_responses_keep_separate_usage(
        self, recorder: _SessionCostRecorder, asynchronous: bool
    ) -> None:
        from dataclasses import dataclass

        from langgraph.graph import END, START, StateGraph

        @dataclass
        class BatchState:
            prompt: str = "hello"

        model = _fake_model(
            _message(_usage(), message_id="batch-1"),
            _message(_usage(), message_id="batch-2"),
        )
        prompts: list[list[BaseMessage]] = [
            [HumanMessage("first")],
            [HumanMessage("second")],
        ]

        def batch(state: BatchState, config: RunnableConfig) -> BatchState:
            model.generate(
                prompts, callbacks=config["callbacks"], metadata=config["metadata"]
            )
            return state

        async def abatch(state: BatchState, config: RunnableConfig) -> BatchState:
            await model.agenerate(
                prompts, callbacks=config["callbacks"], metadata=config["metadata"]
            )
            return state

        builder = StateGraph(BatchState)
        builder.add_node("batch", abatch if asynchronous else batch)
        builder.add_edge(START, "batch")
        builder.add_edge("batch", END)
        graph = builder.compile()
        deliveries: list[tuple[BaseMessage, dict[str, Any]]] = []
        async for message, metadata in graph.astream(
            BatchState(),
            stream_mode="messages",
            config={"configurable": {"thread_id": THREAD_ID}},
        ):
            assert isinstance(message, BaseMessage)
            assert isinstance(metadata, dict)
            deliveries.append((message, metadata))
        stats = SessionStats()
        ledger = {}
        for message, metadata in deliveries:
            record_message_usage(
                stats, message, request_metadata=metadata, recorded_requests=ledger
            )

        assert stats.request_count == 2
        assert stats.input_tokens == 2 * _usage()["input_tokens"]
        assert stats.output_tokens == 2 * _usage()["output_tokens"]
        assert {
            metadata[_MODEL_INVOCATION_METADATA_KEY] for _, metadata in deliveries
        } == {record.invocation_id for record in recorder.drain(THREAD_ID)}
        finalize_recorded_requests(ledger)
        for message, metadata in deliveries:
            assert (
                record_message_usage(
                    stats, message, request_metadata=metadata, recorded_requests=ledger
                )
                is None
            )

    def test_nested_request_emits_provisional_usage(
        self, recorder: _SessionCostRecorder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[dict[str, Any]] = []
        monkeypatch.setattr("langgraph.config.get_stream_writer", lambda: events.append)

        _collect(
            recorder,
            _record(message_id="child-1", usage=_usage(cache_read=200)),
            checkpoint_ns="tools:task|model:call",
        )

        assert events == [
            {
                "type": MODEL_USAGE_EVENT_TYPE,
                "version": 1,
                "request_id": "child-1",
                "usage_metadata": _usage(cache_read=200),
                "model_name": KNOWN_MODEL,
                "provider": KNOWN_PROVIDER,
                "thread_id": THREAD_ID,
                "scope": "tools:task",
                "invocation_id": str(events[0]["invocation_id"]),
            }
        ]
        UUID(events[0]["invocation_id"])
        assert [record.message_id for record in recorder.drain(THREAD_ID)] == [
            "child-1"
        ]

    async def test_nested_event_uses_configured_model_when_response_omits_it(
        self, recorder: _SessionCostRecorder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[dict[str, Any]] = []
        monkeypatch.setattr("langgraph.config.get_stream_writer", lambda: events.append)
        configured_model = "explicit-nested-model"
        model = _fake_model(
            AIMessage(
                content="response",
                id="child-1",
                usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
            )
        )
        _set_configured_model_metadata(model, configured_model, KNOWN_PROVIDER)

        await model.ainvoke(
            "hello",
            config={
                "metadata": {
                    "thread_id": THREAD_ID,
                    "langgraph_checkpoint_ns": "tools:task|model:call",
                }
            },
        )

        assert events[0]["model_name"] == configured_model
        assert events[0]["provider"] == KNOWN_PROVIDER
        # The durable record carries the same identity, so the graph prices the
        # request as the model that served it rather than falling back to the
        # parent graph's checkpointed spec.
        assert recorder.drain(THREAD_ID)[0].model_name == configured_model

    def test_root_or_unidentified_request_does_not_emit(
        self, recorder: _SessionCostRecorder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[dict[str, Any]] = []
        monkeypatch.setattr("langgraph.config.get_stream_writer", lambda: events.append)

        _collect(recorder, _record(message_id="root"))
        _collect(
            recorder,
            _record(message_id=None),
            checkpoint_ns="tools:task|model:call",
        )

        assert events == []
        assert len(recorder.drain(THREAD_ID)) == 2

    def test_root_summarization_emits_start_and_usage(
        self, recorder: _SessionCostRecorder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[dict[str, Any]] = []
        monkeypatch.setattr("langgraph.config.get_stream_writer", lambda: events.append)
        run_id = uuid4()

        recorder.on_chat_model_start(
            {},
            [],
            run_id=run_id,
            metadata={"thread_id": THREAD_ID, "lc_source": "summarization"},
        )
        recorder.on_llm_end(
            LLMResult(
                generations=[
                    [
                        ChatGeneration(
                            message=_message(
                                _usage(),
                                model=KNOWN_MODEL,
                                provider=KNOWN_PROVIDER,
                                message_id="summary-1",
                            )
                        )
                    ]
                ]
            ),
            run_id=run_id,
        )

        assert events[0] == {"type": SUMMARIZATION_STARTED_EVENT_TYPE}
        assert events[1]["type"] == MODEL_USAGE_EVENT_TYPE
        assert events[1]["lc_source"] == "summarization"
        assert events[1]["scope"] == ""
        assert events[1]["request_id"] == "summary-1"

    def test_usage_writer_failure_keeps_the_durable_record(
        self, recorder: _SessionCostRecorder, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(_: object) -> None:
            msg = "stream closed"
            raise RuntimeError(msg)

        monkeypatch.setattr("langgraph.config.get_stream_writer", lambda: fail)

        _collect(
            recorder,
            _record(message_id="child-1"),
            checkpoint_ns="tools:task|model:call",
        )

        assert [record.message_id for record in recorder.drain(THREAD_ID)] == [
            "child-1"
        ]

    def test_thread_comes_from_the_ambient_config_when_metadata_omits_it(
        self, recorder: _SessionCostRecorder
    ) -> None:
        """A side invoke passing its own metadata replaces the ambient copy.

        The Auto classifier and the summarization model both do this, so the
        thread has to be recoverable from the ambient config instead.
        """
        from langchain_core.runnables.config import set_config_context

        run_id = uuid4()
        with set_config_context({"configurable": {"thread_id": THREAD_ID}}) as ctx:
            ctx.run(
                recorder.on_chat_model_start,
                {},
                [],
                run_id=run_id,
                metadata={"lc_source": "auto_mode_classifier"},
            )
        recorder.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=_message(_usage()))]]),
            run_id=run_id,
        )

        assert len(recorder.drain(THREAD_ID)) == 1


_CompiledAgent = CompiledStateGraph[Any, Any, Any, Any]
"""The agent object `create_agent` compiles, as these tests use it."""


class _QueuedFakeModel(_ToolBindingFakeModel):
    """Fake chat model returning queued responses with usage metadata."""

    queue: Any = None
    disable_streaming: bool = True

    def _generate(
        self,
        messages: list[BaseMessage],  # noqa: ARG002  # Chat model interface.
        stop: list[str] | None = None,  # noqa: ARG002  # Chat model interface.
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002  # Chat model interface.
        **kwargs: Any,  # noqa: ARG002  # Chat model interface.
    ) -> ChatResult:
        """Return the next queued response.

        Returns:
            A chat result wrapping the queued message.
        """
        return ChatResult(generations=[ChatGeneration(message=next(self.queue))])


def _fake_model(*messages: AIMessage) -> _QueuedFakeModel:
    """Build a fake model that returns the given responses in order."""
    return _QueuedFakeModel(queue=iter(messages))


class _ResponsesStyleStreamingModel(_QueuedFakeModel):
    """Emit a provider ID first and usage on an ID-less final chunk."""

    disable_streaming: bool = False
    provider_usage_id: bool = False
    fail_first: bool = False
    calls: int = 0

    async def _astream(
        self,
        messages: list[BaseMessage],  # noqa: ARG002
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: AsyncCallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> AsyncIterator[ChatGenerationChunk]:
        self.calls += 1
        yield ChatGenerationChunk(message=AIMessageChunk(content="", id="resp_child"))
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="done",
                id="resp_child" if self.provider_usage_id else None,
                usage_metadata={
                    "input_tokens": 1_000,
                    "output_tokens": 100,
                    "total_tokens": 1_100,
                },
            )
        )
        if self.fail_first and self.calls == 1:
            msg = "Retry after partial usage"
            raise TimeoutError(msg)


class _TwiceMiddleware(AgentMiddleware):
    """Exercise multiple model invocations within a single retry attempt."""

    def __init__(self, *, concurrent: bool) -> None:
        super().__init__()
        self.concurrent = concurrent

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        if self.concurrent:
            return (await asyncio.gather(handler(request), handler(request)))[-1]
        await handler(request)
        return await handler(request)


def _repeating_fake_model(message_id_prefix: str) -> _QueuedFakeModel:
    """Build a fake model with responses to spare, each priced the same."""
    return _QueuedFakeModel(
        queue=(
            _message(_usage(), message_id=f"{message_id_prefix}-{index}")
            for index in range(100)
        )
    )


class _SideInvokeMiddleware(AgentMiddleware):
    """Invoke a model directly around the agent's own call.

    Reproduces how offload/summarization and the Auto classifier spend money:
    a direct `ainvoke` that never reaches `after_model`, with its own `metadata`
    replacing the ambient copy LangGraph populated.
    """

    def __init__(self, model: BaseChatModel, source: str) -> None:
        super().__init__()
        self._model = model
        self._source = source

    @property
    def name(self) -> str:
        """Name instances apart so several can share one middleware stack.

        Returns:
            A per-source middleware name.
        """
        return f"{type(self).__name__}:{self._source}"

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Spend on a side call, then run the agent's own model call.

        Returns:
            The downstream model response.
        """
        await self._model.ainvoke(
            "side call",
            config={
                "run_name": f"dcode_{self._source}",
                "tags": [f"dcode:{self._source}"],
                "metadata": {"lc_source": self._source},
            },
        )
        return await handler(request)


class _AfterModelBarrier(AgentMiddleware):
    """Hold parallel agents after callbacks fire but before cost is drained."""

    def __init__(self, barrier: asyncio.Barrier) -> None:
        super().__init__()
        self._barrier = barrier

    async def aafter_model(
        self,
        state: object,  # noqa: ARG002  # Middleware interface.
        runtime: Runtime[Any],  # noqa: ARG002  # Middleware interface.
    ) -> None:
        """Release both nested cost hooks only after both records exist."""
        await self._barrier.wait()


class _SignalAfterAgent(AgentMiddleware):
    """Signal only after preceding reverse-order completion hooks finish."""

    def __init__(self, event: asyncio.Event) -> None:
        super().__init__()
        self._event = event

    async def aafter_agent(
        self,
        state: object,  # noqa: ARG002  # Middleware interface.
        runtime: Runtime[Any],  # noqa: ARG002  # Middleware interface.
    ) -> None:
        """Release a sibling after this agent has checkpointed its transfer."""
        self._event.set()


class _WaitBeforeAgent(AgentMiddleware):
    """Hold one agent until its sibling has completed."""

    def __init__(self, event: asyncio.Event) -> None:
        super().__init__()
        self._event = event

    async def abefore_agent(
        self,
        state: object,  # noqa: ARG002  # Middleware interface.
        runtime: Runtime[Any],  # noqa: ARG002  # Middleware interface.
    ) -> None:
        """Wait until the completed sibling has persisted its transfer."""
        await self._event.wait()


class TestGraphCostOwnership:
    """Verify the graph alone produces a complete cumulative thread total.

    Every case here runs a real graph with no client attached, so a passing
    assertion on the checkpoint is also the assertion that correctness does not
    depend on the UI consuming anything.
    """

    @staticmethod
    async def _run(
        agent: _CompiledAgent,
        thread_id: str = THREAD_ID,
        messages: list[BaseMessage] | None = None,
    ) -> tuple[float, list[float]]:
        """Run one turn and return the committed total and streamed totals.

        Args:
            agent: Compiled agent to run.
            thread_id: Thread to run on.
            messages: Conversation to send, defaulting to one user message.

        Returns:
            The checkpointed `_session_cost_usd` and every total streamed for
            the client, in order.
        """
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        totals: list[float] = []
        async for chunk in agent.astream(
            {"messages": messages or [HumanMessage("hello")]},
            stream_mode=["messages", "updates", "custom"],
            subgraphs=True,
            config=config,
        ):
            _namespace, mode, data = chunk
            if (
                mode == "custom"
                and isinstance(data, dict)
                and data.get("type") == SESSION_COST_EVENT_TYPE
            ):
                totals.append(data["total"])
        state = await agent.aget_state(config)
        return state.values.get("_session_cost_usd", 0.0), totals

    @staticmethod
    def _one_call_usd() -> float:
        """Return the estimate for a single fake request.

        Returns:
            The per-request cost every case in this class is a multiple of.
        """
        cost_usd = estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER)
        assert cost_usd is not None
        return cost_usd

    def _agent(
        self,
        *,
        model: BaseChatModel,
        tools: list[BaseTool] | None = None,
        middleware: list[AgentMiddleware[Any, Any, Any]] | None = None,
    ) -> _CompiledAgent:
        """Build a checkpointed agent with cost tracking installed.

        Returns:
            The compiled agent.
        """
        stack: list[AgentMiddleware[Any, Any, Any]] = [
            *(middleware or []),
            CostTrackingMiddleware(),
        ]
        return create_agent(
            model=model,
            tools=tools or [],
            middleware=stack,
            checkpointer=InMemorySaver(),
        )

    @pytest.mark.parametrize(
        ("scenario", "provider_usage_id"),
        [
            ("plain", False),
            ("plain", True),
            ("sequential", True),
            ("concurrent", True),
            ("retry", False),
            ("retry", True),
        ],
    )
    async def test_responses_style_stream_and_callback_share_invocation_id(
        self, provider_usage_id: bool, scenario: str
    ) -> None:
        model = _ResponsesStyleStreamingModel(
            provider_usage_id=provider_usage_id, fail_first=scenario == "retry"
        )
        middleware: list[AgentMiddleware[Any, Any, Any]] = [
            CostTrackingMiddleware(nested=True)
        ]
        if scenario != "plain":
            middleware.append(CodeModelRetryMiddleware(max_retries=1))
        if scenario in {"sequential", "concurrent"}:
            middleware.append(_TwiceMiddleware(concurrent=scenario == "concurrent"))
        child = create_agent(model=model, tools=[], middleware=middleware)

        @tool
        async def task(query: str, runtime: ToolRuntime) -> Command[Any]:
            """Run the child model."""
            result = await child.ainvoke({"messages": [HumanMessage(query)]})
            return _subagent_command(result, runtime)

        parent_call = _message(_usage(), message_id="parent-1")
        parent_call.tool_calls = [
            {"name": "task", "args": {"query": "go"}, "id": "t1", "type": "tool_call"}
        ]
        agent = self._agent(
            model=_fake_model(parent_call, _message(_usage(), message_id="parent-2")),
            tools=[task],
        )
        deliveries: list[tuple[str, Any, tuple[tuple[str, ...], str, int] | None]] = []
        active = {}
        async for namespace, mode, data in agent.astream(
            {"messages": [HumanMessage("hello")]},
            stream_mode=["messages", "custom"],
            subgraphs=True,
            config={"configurable": {"thread_id": THREAD_ID}},
        ):
            if not namespace:
                continue
            assert isinstance(namespace, tuple)
            if (
                mode == "custom"
                and isinstance(data, dict)
                and data.get("type") == "model_attempt"
            ):
                if data["phase"] == "start":
                    active[namespace] = (namespace, data["call_id"], data["attempt"])
                else:
                    active.pop(namespace, None)
            elif mode == "messages" or (
                isinstance(data, dict) and data.get("type") == MODEL_USAGE_EVENT_TYPE
            ):
                deliveries.append((mode, data, active.get(namespace)))

        chunks = [
            (message, metadata)
            for mode, data, _scope in deliveries
            if mode == "messages"
            for message, metadata in [data]
            if isinstance(message, AIMessageChunk) and message.usage_metadata
        ]
        events = [data for mode, data, _scope in deliveries if mode == "custom"]
        assert len(chunks) == model.calls
        run_ids = {metadata[_MODEL_INVOCATION_METADATA_KEY] for _, metadata in chunks}
        assert len(run_ids) == model.calls
        assert {event["invocation_id"] for event in events} <= run_ids

        stats = SessionStats()
        ledger = {}
        for mode, data, scope in deliveries:
            if mode == "messages":
                message, metadata = data
                record_message_usage(
                    stats,
                    message,
                    request_metadata=metadata,
                    kind="subagent",
                    recorded_requests=ledger,
                    attempt_scope=scope,
                )
            else:
                record_model_usage_event(
                    stats,
                    data,
                    active_thread_id=THREAD_ID,
                    recorded_requests=ledger,
                    attempt_scope=scope,
                )
        assert model.calls == (1 if scenario == "plain" else 2)
        assert stats.request_count == model.calls
        assert stats.input_tokens == model.calls * _usage()["input_tokens"]
        assert stats.output_tokens == model.calls * _usage()["output_tokens"]
        assert stats.per_kind["subagent"].request_count == model.calls
        finalize_recorded_requests(ledger)
        for message, _metadata in chunks:
            assert (
                record_message_usage(stats, message, recorded_requests=ledger) is None
            )
        for event in events:
            assert (
                record_model_usage_event(stats, event, recorded_requests=ledger) is None
            )
        assert stats.request_count == model.calls

    async def test_streamed_total_matches_the_checkpoint(self) -> None:
        agent = self._agent(model=_fake_model(_message(_usage(), message_id="a")))

        total_usd, totals = await self._run(agent)

        assert totals == [pytest.approx(total_usd)]

    async def test_concurrent_threads_do_not_borrow_each_other_s_spend(
        self,
    ) -> None:
        """The recorder is process-wide, so keying by thread is load-bearing.

        A server process runs many threads against one recorder. If a request
        were ever attributed to the ambient thread rather than its own, one
        user would be billed for another's spend -- and every single-threaded
        case in this class would still pass.
        """
        busy = self._agent(
            model=_fake_model(_message(_usage(), message_id="a")),
            middleware=[
                _SideInvokeMiddleware(
                    _fake_model(_message(_usage(), message_id="busy-side")),
                    "summarization",
                )
            ],
        )
        quiet = self._agent(model=_fake_model(_message(_usage(), message_id="b")))

        (busy_total, _), (quiet_total, _) = await asyncio.gather(
            self._run(busy, thread_id="thread-busy"),
            self._run(quiet, thread_id="thread-quiet"),
        )

        one_call = self._one_call_usd()
        assert busy_total == pytest.approx(2 * one_call)
        assert quiet_total == pytest.approx(one_call)

    async def test_parallel_subagents_are_each_charged_once(self) -> None:
        """Sibling nested graphs claim records from their own checkpoint scope."""
        barrier = asyncio.Barrier(2)

        def child(message_id: str) -> _CompiledAgent:
            middleware: list[AgentMiddleware[Any, Any, Any]] = [
                CostTrackingMiddleware(nested=True),
                _AfterModelBarrier(barrier),
            ]
            return create_agent(
                model=_fake_model(_message(_usage(), message_id=message_id)),
                tools=[],
                middleware=middleware,
            )

        child_a = child("child-a")
        child_b = child("child-b")

        @tool
        async def task_a(query: str, runtime: ToolRuntime) -> Command[Any]:
            """Run the first nested agent."""
            result = await child_a.ainvoke({"messages": [HumanMessage(query)]})
            return _subagent_command(result, runtime)

        @tool
        async def task_b(query: str, runtime: ToolRuntime) -> Command[Any]:
            """Run the second nested agent."""
            result = await child_b.ainvoke({"messages": [HumanMessage(query)]})
            return _subagent_command(result, runtime)

        agent = self._agent(
            model=_fake_model(
                AIMessage(
                    content="",
                    id="parent-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                    response_metadata={
                        "model_name": KNOWN_MODEL,
                        "model_provider": KNOWN_PROVIDER,
                    },
                    tool_calls=[
                        {"name": "task_a", "args": {"query": "a"}, "id": "t1"},
                        {"name": "task_b", "args": {"query": "b"}, "id": "t2"},
                    ],
                ),
                _message(_usage(), message_id="parent-2"),
            ),
            tools=[task_a, task_b],
        )

        total_usd, _totals = await self._run(agent)

        # Two parent calls plus one call from each parallel child.
        assert total_usd == pytest.approx(4 * self._one_call_usd())

    async def test_subagent_spend_survives_restart_during_tool_approval(
        self,
    ) -> None:
        """A nested model checkpoint survives loss of the process recorder."""

        @tool
        def write_file(path: str) -> str:
            """Pretend to write a file."""
            return path

        child_middleware: list[AgentMiddleware[Any, Any, Any]] = [
            HumanInTheLoopMiddleware({"write_file": True}),
            CostTrackingMiddleware(nested=True),
        ]
        child = create_agent(
            model=_fake_model(
                AIMessage(
                    content="",
                    id="child-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                    response_metadata={
                        "model_name": KNOWN_MODEL,
                        "model_provider": KNOWN_PROVIDER,
                    },
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "notes.txt"},
                            "id": "write-1",
                        }
                    ],
                ),
                _message(_usage(), message_id="child-2"),
            ),
            tools=[write_file],
            middleware=child_middleware,
        )

        @tool
        async def task(query: str, runtime: ToolRuntime) -> Command[Any]:
            """Run a nested agent."""
            result = await child.ainvoke({"messages": [HumanMessage(query)]})
            return _subagent_command(result, runtime)

        agent = self._agent(
            model=_fake_model(
                AIMessage(
                    content="",
                    id="parent-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                    response_metadata={
                        "model_name": KNOWN_MODEL,
                        "model_provider": KNOWN_PROVIDER,
                    },
                    tool_calls=[{"name": "task", "args": {"query": "go"}, "id": "t1"}],
                ),
                _message(_usage(), message_id="parent-2"),
            ),
            tools=[task],
        )
        config: RunnableConfig = {"configurable": {"thread_id": THREAD_ID}}
        interrupts: list[Any] = []
        async for _namespace, mode, data in agent.astream(
            {"messages": [HumanMessage("hello")]},
            stream_mode=["updates"],
            subgraphs=True,
            config=config,
        ):
            if mode == "updates" and isinstance(data, dict):
                interrupts.extend(data.get("__interrupt__") or [])

        interrupts_by_id = {interrupt.id: interrupt for interrupt in interrupts}
        assert len(interrupts_by_id) == 1
        (pending_interrupt,) = interrupts_by_id.values()

        # Replacing the recorder simulates a server process restart while the
        # checkpointer and its nested graph state remain durable.
        token = _RECORDER_VAR.set(_SessionCostRecorder())
        try:
            async for _chunk in agent.astream(
                Command(
                    resume={
                        pending_interrupt.id: {
                            "decisions": [ApproveDecision(type="approve")]
                        }
                    }
                ),
                stream_mode=["updates"],
                subgraphs=True,
                config=config,
            ):
                pass
        finally:
            _RECORDER_VAR.reset(token)

        state = await agent.aget_state(config)
        assert state.values.get("_session_cost_usd", 0.0) == pytest.approx(
            4 * self._one_call_usd()
        )

    async def test_completed_sibling_spend_survives_restart_during_approval(
        self,
    ) -> None:
        """A completed sibling is checkpointed before another one interrupts."""
        sibling_completed = asyncio.Event()

        completed_middleware: list[AgentMiddleware[Any, Any, Any]] = [
            _SignalAfterAgent(sibling_completed),
            CostTrackingMiddleware(nested=True),
        ]
        completed_child = create_agent(
            model=_fake_model(_message(_usage(), message_id="completed-child")),
            tools=[],
            middleware=completed_middleware,
        )

        @tool
        def write_file(path: str) -> str:
            """Pretend to write a file."""
            return path

        interrupted_middleware: list[AgentMiddleware[Any, Any, Any]] = [
            _WaitBeforeAgent(sibling_completed),
            HumanInTheLoopMiddleware({"write_file": True}),
            CostTrackingMiddleware(nested=True),
        ]
        interrupted_child = create_agent(
            model=_fake_model(
                AIMessage(
                    content="",
                    id="interrupted-child-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                    response_metadata={
                        "model_name": KNOWN_MODEL,
                        "model_provider": KNOWN_PROVIDER,
                    },
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"path": "notes.txt"},
                            "id": "write-1",
                        }
                    ],
                ),
                _message(_usage(), message_id="interrupted-child-2"),
            ),
            tools=[write_file],
            middleware=interrupted_middleware,
        )

        subagents = SubAgentMiddleware(
            backend=StateBackend(),
            subagents=[
                {
                    "name": "completed",
                    "description": "Complete before the other agent interrupts.",
                    "runnable": completed_child,
                },
                {
                    "name": "interrupted",
                    "description": "Request approval after the sibling completes.",
                    "runnable": interrupted_child,
                },
            ],
            private_state_keys=frozenset({"_session_cost_usd"}),
        )

        agent = self._agent(
            model=_fake_model(
                AIMessage(
                    content="",
                    id="parent-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                    response_metadata={
                        "model_name": KNOWN_MODEL,
                        "model_provider": KNOWN_PROVIDER,
                    },
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {
                                "description": "complete",
                                "subagent_type": "completed",
                            },
                            "id": "t1",
                        },
                        {
                            "name": "task",
                            "args": {
                                "description": "interrupt",
                                "subagent_type": "interrupted",
                            },
                            "id": "t2",
                        },
                    ],
                ),
                _message(_usage(), message_id="parent-2"),
            ),
            middleware=[subagents],
        )
        config: RunnableConfig = {"configurable": {"thread_id": THREAD_ID}}
        interrupts: list[Any] = []
        async for _namespace, mode, data in agent.astream(
            {"messages": [HumanMessage("hello")]},
            stream_mode=["updates"],
            subgraphs=True,
            config=config,
        ):
            if mode == "updates" and isinstance(data, dict):
                interrupts.extend(data.get("__interrupt__") or [])

        interrupts_by_id = {interrupt.id: interrupt for interrupt in interrupts}
        assert len(interrupts_by_id) == 1
        (pending_interrupt,) = interrupts_by_id.values()

        paused = await agent.aget_state(config)
        transfers = paused.values.get("_session_cost_transfers")
        assert isinstance(transfers, dict)
        assert len(transfers) == 1
        assert sum(transfer["cost_usd"] for transfer in transfers.values()) == (
            pytest.approx(self._one_call_usd())
        )

        token = _RECORDER_VAR.set(_SessionCostRecorder())
        try:
            async for _chunk in agent.astream(
                Command(
                    resume={
                        pending_interrupt.id: {
                            "decisions": [ApproveDecision(type="approve")]
                        }
                    }
                ),
                stream_mode=["updates"],
                subgraphs=True,
                config=config,
            ):
                pass
        finally:
            _RECORDER_VAR.reset(token)

        state = await agent.aget_state(config)
        assert state.values.get("_session_cost_usd", 0.0) == pytest.approx(
            5 * self._one_call_usd()
        )

    async def test_every_source_in_one_turn_is_charged_once_and_accumulates(
        self,
    ) -> None:
        """Assistant, subagent, offload, and Auto spend add up across turns.

        Also pins the resume property the status bar depends on: a second turn
        adds to the committed total rather than restarting it.
        """
        child = create_agent(
            model=_fake_model(_message(_usage(), message_id="child")),
            tools=[],
            middleware=[CostTrackingMiddleware(nested=True)],
        )

        @tool
        async def task(query: str, runtime: ToolRuntime) -> Command[Any]:
            """Run a nested agent."""
            result = await child.ainvoke({"messages": [HumanMessage(query)]})
            return _subagent_command(result, runtime)

        agent = self._agent(
            model=_fake_model(
                AIMessage(
                    content="",
                    id="parent-1",
                    usage_metadata=_usage(),  # ty: ignore[invalid-argument-type]
                    response_metadata={
                        "model_name": KNOWN_MODEL,
                        "model_provider": KNOWN_PROVIDER,
                    },
                    tool_calls=[{"name": "task", "args": {"query": "go"}, "id": "t1"}],
                ),
                _message(_usage(), message_id="parent-2"),
                _message(_usage(), message_id="parent-3"),
            ),
            tools=[task],
            middleware=[
                _SideInvokeMiddleware(
                    _repeating_fake_model("summary"), "summarization"
                ),
                _SideInvokeMiddleware(
                    _repeating_fake_model("decision"), "auto_mode_classifier"
                ),
            ],
        )

        total_usd, totals = await self._run(agent)

        # Two model steps, each preceded by a summarization and a classifier
        # call, plus the one nested call: 2 + 4 + 1.
        assert total_usd == pytest.approx(7 * self._one_call_usd())
        assert totals[-1] == pytest.approx(total_usd)

        second_total_usd, _totals = await self._run(agent)

        # One more step with its two side calls, on top of the first turn.
        assert second_total_usd == pytest.approx(10 * self._one_call_usd())


async def test_side_question_cost_is_durable_without_another_turn(
    recorder: _SessionCostRecorder,
    side_cost_db: Path,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from deepagents_code import offload_api
    from deepagents_code.btw import BtwOperation
    from deepagents_code.btw_cost import load_cost
    from deepagents_code.client.remote_client import RemoteAgent

    agent = create_agent(
        model=_fake_model(
            _message(_usage(), message_id="main-1"),
            _message(_usage(), message_id="main-2"),
        ),
        tools=[],
        middleware=[CostTrackingMiddleware()],
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": THREAD_ID}}
    await agent.ainvoke({"messages": [HumanMessage("main")]}, config)
    checkpoint = await agent.aget_state(config)
    before = cast("CostState", checkpoint.values)
    one_call = before["_session_cost_usd"]
    assert one_call > 0
    operation = BtwOperation(
        _fake_model(_message(_usage(), message_id="side")), "system", None
    )
    server = SimpleNamespace(backend=SimpleNamespace(_dcode_btw=operation))
    threads = SimpleNamespace(get_state=AsyncMock(return_value={"values": before}))
    with (
        patch("deepagents_code.btw_api.require_thread_workspace", new=AsyncMock()),
        patch.object(offload_api, "get_server_runtime", AsyncMock(return_value=server)),
        patch.object(
            offload_api, "_thread_client", return_value=SimpleNamespace(threads=threads)
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=offload_api.app), base_url="http://test"
        ) as client:
            response = await client.post(
                f"/dcode/threads/{THREAD_ID}/btw",
                json={"question": "side question", "workspace": {}},
            )
    assert response.status_code == 200
    cost = response.json()["cost"]
    assert (await agent.aget_state(config)).values == before
    assert recorder.drain(THREAD_ID) == []
    assert cost is not None
    assert cost["total_cost_usd"] == pytest.approx(one_call)

    # Recreate the reader with no process-local accounting state. It must show
    # the persisted side spend even though no subsequent graph turn occurred.
    assert await asyncio.to_thread(side_cost_db.exists)
    saved = await asyncio.to_thread(load_cost, THREAD_ID)
    assert saved == cost
    remote = RemoteAgent("http://test")
    graph = MagicMock()
    graph.aget_state = AsyncMock(return_value=checkpoint)

    async def read_cost(path: str) -> dict[str, object]:
        async with AsyncClient(
            transport=ASGITransport(app=offload_api.app), base_url="http://test"
        ) as client:
            with patch.object(
                offload_api,
                "_thread_client",
                side_effect=AssertionError("Side costs must not read graph state"),
            ):
                response = await client.get(path)
        assert response.status_code == 200
        return response.json()

    graph.client.http.get = read_cost
    remote._graph = graph
    restored = await remote.aget_state(dict(config))
    assert restored is checkpoint
    display_cost = await remote.aget_session_cost(dict(config), checkpoint=before)
    assert display_cost is not None
    assert display_cost["total"] == pytest.approx(2 * one_call)
    assert display_cost["breakdown"] is not None
    assert display_cost["breakdown"]["request_count"] == 2

    events = [
        event
        async for event in agent.astream(
            {"messages": [HumanMessage("continue")]}, config, stream_mode="custom"
        )
    ]
    totals = [event["total"] for event in events if event.get("type") == "session_cost"]
    assert totals[-1] == pytest.approx(2 * one_call)
    after = (await agent.aget_state(config)).values
    display_cost = await remote.aget_session_cost(dict(config), checkpoint=after)
    assert display_cost is not None
    assert display_cost["total"] == pytest.approx(3 * one_call)
    assert display_cost["breakdown"] is not None
    assert display_cost["breakdown"]["request_count"] == 3
    assert after["_session_cost_usd"] == pytest.approx(2 * one_call)
    assert len(after["messages"]) == 4
    assert recorder.drain(THREAD_ID) == []


@pytest.mark.parametrize("history", ["new", "legacy", "accounted"])
@pytest.mark.usefixtures("side_cost_db")
async def test_side_question_cost_completeness_from_serialized_history(
    history: str,
) -> None:
    from httpx import ASGITransport, AsyncClient

    from deepagents_code import offload_api
    from deepagents_code.btw import BtwOperation
    from deepagents_code.btw_cost import load_cost

    messages = [HumanMessage("Main question").model_dump()]
    if history != "new":
        messages.append(AIMessage("Earlier answer").model_dump())
    values: dict[str, object] = {"messages": messages}
    if history == "accounted":
        values["_session_cost_breakdown"] = cost_tracking._empty_cost_breakdown()
    before = deepcopy(values)
    operation = BtwOperation(
        _fake_model(_message(_usage(), message_id="side")), "system", None
    )
    server = SimpleNamespace(backend=SimpleNamespace(_dcode_btw=operation))
    threads = SimpleNamespace(get_state=AsyncMock(return_value={"values": values}))
    with (
        patch("deepagents_code.btw_api.require_thread_workspace", new=AsyncMock()),
        patch.object(offload_api, "get_server_runtime", AsyncMock(return_value=server)),
        patch.object(
            offload_api, "_thread_client", return_value=SimpleNamespace(threads=threads)
        ),
    ):
        async with AsyncClient(
            transport=ASGITransport(app=offload_api.app), base_url="http://test"
        ) as client:
            response = await client.post(
                f"/dcode/threads/{THREAD_ID}/btw",
                json={"question": "side question", "workspace": {}},
            )
            display = await client.get(f"/dcode/threads/{THREAD_ID}/cost")

    assert response.status_code == display.status_code == 200
    cost = response.json()["cost"]
    assert cost["total_cost_usd"] > 0
    assert cost["request_count"] == 1
    assert cost["historical_complete"] is (history != "legacy")
    assert display.json()["cost"]["historical_complete"] is (history != "legacy")
    assert await asyncio.to_thread(load_cost, THREAD_ID) == cost
    assert values == before


@pytest.fixture
def side_cost_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use a real, isolated sessions database for side-question accounting."""
    from deepagents_code import btw_cost

    path = tmp_path / "sessions.db"
    monkeypatch.setattr(btw_cost, "_database_path", lambda: path)
    monkeypatch.setattr(btw_cost, "_PENDING_COSTS", {})
    return path


@pytest.mark.parametrize("outcome", ["automatic", "rejected", "invalid", "switched"])
@pytest.mark.usefixtures("side_cost_db")
async def test_thread_naming_cost_is_durable_and_updates_display(
    recorder: _SessionCostRecorder,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.btw_cost import load_cost
    from deepagents_code.client.remote_client import RemoteAgent
    from deepagents_code.config import ModelResult
    from deepagents_code.tui.modals.session_cost import SessionCostWarningScreen

    response = _message(_usage(), message_id="naming")
    response.content = "" if outcome == "invalid" else "Cache repair"
    # The dedicated naming model's identity must survive absent response metadata.
    response.response_metadata = {}
    model = _fake_model(response)
    _set_configured_model_metadata(model, KNOWN_MODEL, KNOWN_PROVIDER)
    monkeypatch.setattr(
        "deepagents_code.config.create_model",
        lambda *_args, **_kwargs: ModelResult(model, KNOWN_MODEL, KNOWN_PROVIDER),
    )
    state = {
        "messages": [HumanMessage("Fix caching"), AIMessage("Here is the fix")],
        "_model_spec": "other:chat-model",
        "_session_cost_usd": 1.0,
    }
    app = DeepAgentsApp(thread_id=THREAD_ID)
    remote = RemoteAgent("http://test")
    remote._cost_tracker(THREAD_ID).update_graph(1.0, None)
    monkeypatch.setattr(app, "_remote_agent", lambda: remote)
    monkeypatch.setattr(app, "_get_thread_state_values", AsyncMock(return_value=state))
    monkeypatch.setattr(app, "notify", MagicMock())
    monkeypatch.setattr(app, "call_after_refresh", MagicMock())
    monkeypatch.setattr(app, "_refresh_thread_name_selectors", MagicMock())
    monkeypatch.setattr(
        "deepagents_code.sessions.get_thread_name", AsyncMock(return_value=None)
    )
    rename = AsyncMock(return_value=True)
    monkeypatch.setattr("deepagents_code.sessions.rename_thread", rename)
    show_warning = MagicMock()
    monkeypatch.setattr(app, "push_screen", show_warning)
    app._session_cost_usd = 1.0
    app._provisional_cost_usd = 0.5
    app._session_cost_warning_threshold_usd = 1.0

    # A main request awaiting settlement must not be drained with the title.
    await _fake_model(_message(_usage(), message_id="main")).ainvoke(
        [HumanMessage("main")], config={"metadata": {"thread_id": THREAD_ID}}
    )
    app._start_thread_name_generation(
        THREAD_ID,
        f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
        automatic=outcome == "automatic",
    )
    if outcome == "switched":
        app._lc_thread_id = "other-thread"
    await asyncio.gather(*app._thread_name_tasks.values())

    saved = await asyncio.to_thread(load_cost, THREAD_ID)
    assert saved is not None
    expected = estimate_cost(_usage(), KNOWN_MODEL, KNOWN_PROVIDER)
    assert expected is not None
    assert expected > 0
    assert saved["total_cost_usd"] == pytest.approx(expected)
    assert saved["request_count"] == 1
    assert await asyncio.to_thread(load_cost, "other-thread") is None
    assert [record.message_id for record in recorder.drain(THREAD_ID)] == ["main"]
    assert cost_tracking._RECORDER.drain(THREAD_ID) == []
    assert state["_session_cost_usd"] == pytest.approx(1.0)
    assert app._provisional_cost_usd == pytest.approx(0.5)
    cached = remote.get_cached_session_cost({"configurable": {"thread_id": THREAD_ID}})
    assert cached is not None
    assert cached["total"] == pytest.approx(1.0 + expected)
    if outcome == "switched":
        assert app._session_cost_usd == pytest.approx(1.0)
        show_warning.assert_not_called()
    else:
        assert app._session_cost_usd == pytest.approx(1.0 + expected)
        assert isinstance(show_warning.call_args.args[0], SessionCostWarningScreen)
    if outcome == "automatic":
        rename.assert_awaited_once_with(THREAD_ID, "Cache repair", only_if_unnamed=True)
    else:
        rename.assert_not_awaited()


@pytest.mark.parametrize("saved_before_deletion", [False, True])
async def test_thread_deletion_erases_cost_and_discards_late_settlements(
    side_cost_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    saved_before_deletion: bool,
) -> None:
    from deepagents_code import btw_cost, sessions
    from deepagents_code.btw import BtwOperation

    monkeypatch.setattr(sessions, "get_db_path", lambda: side_cost_db)
    operation = BtwOperation(_repeating_fake_model("answer"), "system", None)

    async def answer(thread_id: str) -> tuple[str, cost_tracking.CostBreakdown | None]:
        return await btw_cost.answer_with_cost(
            operation.answer(thread_id, {}, "aside"),
            thread_id=thread_id,
            state={"messages": []},
        )

    if saved_before_deletion:
        await answer(THREAD_ID)
    with monkeypatch.context() as failure:
        failure.setattr(
            btw_cost,
            "_read_cost",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )
        text, cost = await answer(THREAD_ID)
        assert text
        assert cost is None
    await sessions.delete_thread(THREAD_ID)
    # Retrying an old charge and completing another answer cannot restore spend.
    assert await asyncio.to_thread(btw_cost.load_cost, THREAD_ID) is None
    text, cost = await answer(THREAD_ID)
    assert text
    assert cost is None
    assert await asyncio.to_thread(btw_cost.load_cost, THREAD_ID) is None
    _, other_cost = await answer("other-thread")
    assert other_cost is not None
    assert other_cost["request_count"] == 1


@pytest.mark.parametrize("retry_with_answer", [False, True])
async def test_failed_side_costs_remain_retryable(
    recorder: _SessionCostRecorder,
    side_cost_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retry_with_answer: bool,
) -> None:
    from deepagents_code import btw_cost
    from deepagents_code.btw import BtwOperation

    await _fake_model(_message(_usage(), message_id="main")).ainvoke(
        [HumanMessage("main")], config={"metadata": {"thread_id": THREAD_ID}}
    )
    operation = BtwOperation(
        _fake_model(_message(_usage()), _message(_usage())), "system", None
    )

    async def answer() -> tuple[str, cost_tracking.CostBreakdown | None]:
        return await btw_cost.answer_with_cost(
            operation.answer(THREAD_ID, {}, "aside"),
            thread_id=THREAD_ID,
            state={"messages": []},
        )

    # Fail inside the transaction, after usage has been drained for pricing.
    with monkeypatch.context() as failure:
        failure.setattr(
            btw_cost,
            "_read_cost",
            MagicMock(side_effect=sqlite3.OperationalError("database is locked")),
        )
        text, cost = await answer()
        assert text
        assert cost is None
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            await asyncio.to_thread(btw_cost.load_cost, THREAD_ID)

    if retry_with_answer:
        _, cost = await answer()
    else:
        # Concurrent readers must persist the recovered charge exactly once.
        costs = await asyncio.gather(
            *(asyncio.to_thread(btw_cost.load_cost, THREAD_ID) for _ in range(2))
        )
        cost = costs[0]
        assert costs[1] == cost
    assert await asyncio.to_thread(side_cost_db.exists)
    assert cost is not None
    count = 2 if retry_with_answer else 1
    assert cost["request_count"] == count
    estimate = estimate_cost(_usage(), KNOWN_MODEL, provider=KNOWN_PROVIDER)
    assert estimate is not None
    assert cost["total_cost_usd"] == pytest.approx(count * estimate)
    assert await asyncio.to_thread(btw_cost.load_cost, THREAD_ID) == cost
    assert await asyncio.to_thread(btw_cost.load_cost, "other-thread") is None
    assert [record.message_id for record in recorder.drain(THREAD_ID)] == ["main"]


@pytest.mark.parametrize("failure_stage", ["pricing", "persistence"])
async def test_failed_side_costs_release_conversation(
    side_cost_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    from deepagents_code import btw_cost
    from deepagents_code.btw import BtwOperation

    operation = BtwOperation(_fake_model(_message(_usage())), "system", None)
    message = AIMessage("Earlier conversation with potentially large attachments")
    reference = weakref.ref(message)
    state: CostState = {"messages": [message]}
    estimate = estimate_cost(_usage(), KNOWN_MODEL, provider=KNOWN_PROVIDER)
    with monkeypatch.context() as failure:
        failure.setattr(
            btw_cost,
            "_price_operation_records" if failure_stage == "pricing" else "_read_cost",
            MagicMock(side_effect=OSError("temporarily unavailable")),
        )
        text, cost = await btw_cost.answer_with_cost(
            operation.answer(THREAD_ID, {}, "aside"),
            thread_id=THREAD_ID,
            state=state,
        )
        assert text
        assert cost is None

    del state, message
    gc.collect()
    assert reference() is None
    if failure_stage == "persistence":
        # Saving an already priced charge must work even if pricing goes offline.
        monkeypatch.setattr(
            cost_tracking,
            "_request_estimate",
            MagicMock(side_effect=OSError("pricing unavailable")),
        )
    saved = await asyncio.to_thread(btw_cost.load_cost, THREAD_ID)
    assert await asyncio.to_thread(side_cost_db.exists)
    assert saved is not None
    assert estimate is not None
    assert saved["total_cost_usd"] == pytest.approx(estimate)
    assert saved["request_count"] == 1
    assert saved["historical_complete"] is False


async def test_concurrent_side_costs_do_not_claim_main_run_usage(
    recorder: _SessionCostRecorder, side_cost_db: Path
) -> None:
    from deepagents_code.btw import BtwOperation
    from deepagents_code.btw_cost import answer_with_cost, load_cost

    await _fake_model(_message(_usage(), message_id="main")).ainvoke(
        [HumanMessage("main")], config={"metadata": {"thread_id": THREAD_ID}}
    )
    operation = BtwOperation(
        _fake_model(_message(_usage()), _message(_usage())), "system", None
    )
    await asyncio.gather(
        *(
            answer_with_cost(
                operation.answer(THREAD_ID, {}, "aside"),
                thread_id=THREAD_ID,
                state={"messages": []},
            )
            for _ in range(2)
        )
    )
    assert await asyncio.to_thread(side_cost_db.exists)
    saved = await asyncio.to_thread(load_cost, THREAD_ID)
    assert saved is not None
    assert saved["request_count"] == 2
    assert saved["total_cost_usd"] > 0
    assert await asyncio.to_thread(load_cost, "other-thread") is None
    assert [record.message_id for record in recorder.drain(THREAD_ID)] == ["main"]


async def test_cancelling_side_answer_finishes_started_cost_write(
    recorder: _SessionCostRecorder, side_cost_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepagents_code import btw_cost
    from deepagents_code.btw import BtwOperation
    from deepagents_code.btw_cost import answer_with_cost, load_cost

    started = threading.Event()
    release = threading.Event()
    write = btw_cost._persist_cost

    def blocked_write(
        thread_id: str, charge: cost_tracking.CostBreakdown
    ) -> cost_tracking.CostBreakdown | None:
        started.set()
        assert release.wait(5)
        return write(thread_id, charge)

    monkeypatch.setattr(btw_cost, "_persist_cost", blocked_write)
    operation = BtwOperation(_fake_model(_message(_usage())), "system", None)
    task = asyncio.create_task(
        answer_with_cost(
            operation.answer(THREAD_ID, {}, "aside"),
            thread_id=THREAD_ID,
            state={"messages": []},
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await asyncio.to_thread(side_cost_db.exists)
    saved = await asyncio.to_thread(load_cost, THREAD_ID)
    assert saved is not None
    assert saved["request_count"] == 1
    assert recorder.drain(THREAD_ID) == []


@pytest.mark.usefixtures("side_cost_db")
async def test_streamed_side_answer_persists_completed_usage(
    recorder: _SessionCostRecorder,
) -> None:
    from deepagents_code.btw import BtwOperation
    from deepagents_code.btw_cost import answer_with_cost, load_cost

    operation = BtwOperation(_ResponsesStyleStreamingModel(), "system", None)
    on_text = AsyncMock()
    text, cost = await answer_with_cost(
        operation.answer(THREAD_ID, {}, "why", on_text=on_text),
        thread_id=THREAD_ID,
        state={"messages": [], "_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}"},
    )
    assert text == "done"
    on_text.assert_awaited_once_with("done")
    assert cost is not None
    assert cost["request_count"] == 1
    assert cost["total_cost_usd"] > 0
    assert await asyncio.to_thread(load_cost, THREAD_ID) == cost
    assert recorder.drain(THREAD_ID) == []


async def _write_usage_checkpoint(path: Path, values: dict[str, object]) -> None:
    """Commit one root checkpoint to a real SQLite checkpoint DB."""
    from langgraph.checkpoint.base import empty_checkpoint
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = values
    config: RunnableConfig = {
        "configurable": {"thread_id": THREAD_ID, "checkpoint_ns": ""}
    }
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        await saver.aput(config, checkpoint, {}, {})


def _usage_reader(app: Starlette) -> Callable[[str], Awaitable[object]]:
    """Serve `RemoteAgent` HTTP reads from the in-process dcode routes."""
    from httpx import ASGITransport, AsyncClient

    async def read(path: str) -> object:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get(path)
        assert response.status_code == 200
        return response.json()

    return read


async def test_usage_route_settles_cost_and_cache_without_full_state(
    side_cost_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime

    from deepagents_code import btw_api, btw_cost, offload_api
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.remote_client import RemoteAgent

    monkeypatch.setattr(btw_api, "_database_path", lambda: side_cost_db)
    requested_at = datetime.now(UTC).isoformat()
    await _write_usage_checkpoint(
        side_cost_db,
        {
            "messages": [HumanMessage("history " * 1000)],
            "_session_cost_usd": 1.25,
            "_last_model_request_at": requested_at,
            "_last_cache_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
            "goal": "not a usage channel",
        },
    )
    side = cost_tracking._empty_cost_breakdown()
    side.update(total_cost_usd=0.5, request_count=1)
    await asyncio.to_thread(btw_cost._persist_cost, THREAD_ID, side)

    remote = RemoteAgent("http://test")
    remote._graph = MagicMock()
    remote._graph.client.http.get = _usage_reader(offload_api.app)
    app = DeepAgentsApp(agent=MagicMock(), thread_id=THREAD_ID)
    monkeypatch.setattr(app, "_remote_agent", lambda: remote)
    full_state = AsyncMock(side_effect=AssertionError("full state was read"))
    monkeypatch.setattr(app, "_get_thread_state_values", full_state)
    activity = AsyncMock()
    monkeypatch.setattr("deepagents_code.sessions.refresh_thread_activity", activity)

    await app._sync_session_cost_from_checkpoint()

    full_state.assert_not_awaited()
    assert app._displayed_cost_usd == pytest.approx(1.75)
    assert app._last_model_request_at == requested_at
    assert app._last_cache_model_spec == f"{KNOWN_PROVIDER}:{KNOWN_MODEL}"
    activity.assert_awaited_once_with(THREAD_ID, datetime.fromisoformat(requested_at))
    usage = await _usage_reader(offload_api.app)(f"/dcode/threads/{THREAD_ID}/usage")
    assert usage == {
        "cost": side,
        "checkpoint": {
            "_session_cost_usd": 1.25,
            "_last_model_request_at": requested_at,
            "_last_cache_model_spec": f"{KNOWN_PROVIDER}:{KNOWN_MODEL}",
        },
    }


@pytest.mark.parametrize("database", ["missing", "empty", "other-thread"])
async def test_usage_route_reports_no_channels_without_a_checkpoint(
    database: str, side_cost_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepagents_code import btw_api, offload_api

    monkeypatch.setattr(btw_api, "_database_path", lambda: side_cost_db)
    if database == "empty":
        await asyncio.to_thread(lambda: sqlite3.connect(side_cost_db).close())
    elif database == "other-thread":
        await _write_usage_checkpoint(side_cost_db, {"_session_cost_usd": 1.0})
    thread_id = "another-thread" if database == "other-thread" else THREAD_ID
    usage = await _usage_reader(offload_api.app)(f"/dcode/threads/{thread_id}/usage")
    assert usage == {"cost": None, "checkpoint": {}}


def _append(
    base: list[BaseMessage], writes: Sequence[list[BaseMessage]]
) -> list[BaseMessage]:
    return [*base, *(message for write in writes for message in write)]


@dataclass
class _SnapshotState:
    """Graph state whose `messages` channel snapshots on every update.

    The dcode agent stores `messages` in a LangGraph `DeltaChannel` too.
    """

    messages: Annotated[
        list[BaseMessage], DeltaChannel(_append, snapshot_frequency=1)
    ] = field(default_factory=list)
    _session_cost_usd: float = 0.0


async def _run_to_message_snapshot(path: Path) -> None:
    """Run a graph whose latest checkpoint stores a `messages` snapshot.

    With `durability="exit"`, a run that ends on a channel snapshot stores the
    whole list in its one checkpoint.
    """
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.graph import END, START, StateGraph

    def reply(state: _SnapshotState) -> dict[str, object]:
        answer = AIMessage(f"reply {len(state.messages)}")
        return {"messages": [answer], "_session_cost_usd": 1.25}

    builder = StateGraph(_SnapshotState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    config: RunnableConfig = {"configurable": {"thread_id": THREAD_ID}}
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        graph = builder.compile(checkpointer=saver)
        prompt = _SnapshotState([HumanMessage("history")])
        await graph.ainvoke(prompt, config, durability="exit")
        stored = await saver.aget_tuple(config)
    assert stored is not None
    assert "messages" in stored.checkpoint["channel_values"]


async def test_usage_route_leaves_a_stored_message_snapshot_unbuilt(
    side_cost_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The usage read does not build the history that the checkpoint stores.

    The client reads usage after every turn, so a read that builds each message
    of a snapshot grows with the thread.
    """
    from deepagents_code import btw_api, offload_api

    monkeypatch.setattr(btw_api, "_database_path", lambda: side_cost_db)
    await _run_to_message_snapshot(side_cost_db)
    built: list[BaseMessage] = []
    build = BaseMessage.__init__

    def record(message: BaseMessage, *args: Any, **kwargs: Any) -> None:
        built.append(message)
        build(message, *args, **kwargs)

    monkeypatch.setattr(BaseMessage, "__init__", record)

    usage = await _usage_reader(offload_api.app)(f"/dcode/threads/{THREAD_ID}/usage")

    assert usage == {"cost": None, "checkpoint": {"_session_cost_usd": 1.25}}
    assert built == []


async def test_usage_read_builds_an_object_stored_in_a_usage_channel(
    side_cost_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A usage channel that holds a serialized object is still read in full."""
    from datetime import UTC, datetime

    from deepagents_code import btw_api

    monkeypatch.setattr(btw_api, "_database_path", lambda: side_cost_db)
    requested_at = datetime.now(UTC)
    values: dict[str, object] = {
        "_session_cost_usd": 1.25,
        "_last_model_request_at": requested_at,
        "_last_cache_params": {"since": [requested_at]},
    }
    await _write_usage_checkpoint(
        side_cost_db, {**values, "messages": [HumanMessage("history")]}
    )

    usage = await asyncio.to_thread(btw_api._read_usage_channels, THREAD_ID)

    assert usage == values


@pytest.fixture
def fresh_usage_serializers() -> Iterator[None]:
    """Rebuild the usage route's cached serializers around a test that swaps them."""
    from deepagents_code import btw_api

    # A test can replace these functions; teardown can run before that is undone.
    light, full = btw_api._light_serializer, btw_api._serializer

    def reset() -> None:
        light.cache_clear()
        full.cache_clear()
        btw_api._LIGHT_DECODE_FAILURE_LOGGED.clear()

    reset()
    yield
    reset()


@pytest.mark.usefixtures("fresh_usage_serializers")
async def test_usage_read_works_when_langgraph_rejects_the_unpack_hook(
    side_cost_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without LangGraph's internal unpack hook the read is slower, not wrong."""
    from langgraph.checkpoint.serde import jsonplus

    from deepagents_code import btw_api

    class WithoutUnpackHook(jsonplus.JsonPlusSerializer):
        def __init__(self) -> None:
            super().__init__()

    monkeypatch.setattr(btw_api, "_database_path", lambda: side_cost_db)
    monkeypatch.setattr(jsonplus, "JsonPlusSerializer", WithoutUnpackHook)
    await _write_usage_checkpoint(
        side_cost_db,
        {"messages": [HumanMessage("history")], "_session_cost_usd": 1.25},
    )

    with caplog.at_level(logging.WARNING, logger="deepagents_code.btw_api"):
        usage = await asyncio.to_thread(btw_api._read_usage_channels, THREAD_ID)

    assert usage == {"_session_cost_usd": 1.25}
    assert "did not accept a custom unpack hook" in caplog.text


@pytest.mark.usefixtures("fresh_usage_serializers")
async def test_row_that_the_light_decode_cannot_read_is_reported_one_time(
    side_cost_db: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each usage read of such a row fails the same way, so one record is enough."""
    from deepagents_code import btw_api

    class Unreadable:
        def loads_typed(self, _data: tuple[str, bytes]) -> dict[str, object]:
            msg = "row that the light decode cannot read"
            raise ValueError(msg)

    monkeypatch.setattr(btw_api, "_database_path", lambda: side_cost_db)
    monkeypatch.setattr(btw_api, "_light_serializer", Unreadable)
    await _write_usage_checkpoint(side_cost_db, {"_session_cost_usd": 1.25})

    with caplog.at_level(logging.WARNING, logger="deepagents_code.btw_api"):
        reads = [
            await asyncio.to_thread(btw_api._read_usage_channels, THREAD_ID)
            for _ in range(2)
        ]

    assert reads == [{"_session_cost_usd": 1.25}] * 2
    assert caplog.text.count("Light decode of a checkpoint failed") == 1


async def test_server_without_usage_route_falls_back_to_full_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx import Request, Response
    from langgraph_sdk.errors import NotFoundError

    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.remote_client import RemoteAgent

    side = cost_tracking._empty_cost_breakdown()
    side.update(total_cost_usd=0.5, request_count=1)

    missing = NotFoundError(
        "Not found",
        response=Response(404, request=Request("GET", "http://test/usage")),
        body=None,
    )

    def read(path: str) -> object:
        if path.endswith("/usage"):
            raise missing
        return {"cost": side}

    remote = RemoteAgent("http://test")
    remote._graph = MagicMock()
    http_get = AsyncMock(side_effect=read)
    remote._graph.client.http.get = http_get
    app = DeepAgentsApp(agent=MagicMock(), thread_id=THREAD_ID)
    monkeypatch.setattr(app, "_remote_agent", lambda: remote)
    full_state = AsyncMock(return_value={"_session_cost_usd": 2.0})
    monkeypatch.setattr(app, "_get_thread_state_values", full_state)

    for _ in range(2):
        await app._sync_session_cost_from_checkpoint()

    assert app._displayed_cost_usd == pytest.approx(2.5)
    assert full_state.await_count == 2
    # A missing route is remembered, so later turns skip the extra request.
    routes = [call.args[0].rsplit("/", 1)[-1] for call in http_get.await_args_list]
    assert routes == ["usage", "cost", "cost"]
