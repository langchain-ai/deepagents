"""Tests for CI shard planning (see `_sharding.py`)."""

from __future__ import annotations

import pytest

from unit_tests._sharding import (
    ShardPlan,
    discover_test_files,
    load_weights,
    parse_shard,
    plan_shards,
)

FILES: list[str] = [f"test_{name}.py" for name in "abcdefghij"]


def _plans(weights: dict[str, float], total: int = 3) -> list[ShardPlan]:
    return [plan_shards(FILES, weights, index, total) for index in range(total)]


def test_every_test_runs_on_exactly_one_shard() -> None:
    weights: dict[str, float] = {f: float(i + 1) for i, f in enumerate(FILES)} | {
        "test_j.py": 100.0
    }
    plans = _plans(weights)
    for f in FILES:
        nodeids = [f"{f}::test_{n}" for n in range(50)]
        for nodeid in nodeids:
            runs = [p.collects(f) and p.keeps(f, nodeid) for p in plans]
            assert runs.count(True) == 1, (f, nodeid)


def test_large_file_is_split_and_small_files_are_owned() -> None:
    weights: dict[str, float] = dict.fromkeys(FILES, 1.0) | {"test_j.py": 100.0}
    plan = plan_shards(FILES, weights, 0, 3)
    assert plan.split == frozenset({"test_j.py"})
    assert set(plan.owner) == set(FILES) - {"test_j.py"}


def test_packing_balances_by_weight() -> None:
    weights: dict[str, float] = {f: float(i + 1) for i, f in enumerate(FILES)}
    plans = _plans(weights)
    loads = [
        sum(weights[f] for f, shard in plans[0].owner.items() if shard == i)
        for i in range(3)
    ]
    assert max(loads) - min(loads) <= max(weights.values())


def test_plan_is_deterministic_and_shared_by_every_shard() -> None:
    weights: dict[str, float] = {f: float(len(f) % 3) for f in FILES}
    plans = _plans(weights)
    assert all(p.owner == plans[0].owner for p in plans)
    assert plan_shards(FILES, weights, 1, 3) == plans[1]


def test_unknown_files_get_the_median_weight() -> None:
    # Only half the files have data; the rest must still be assigned.
    weights: dict[str, float] = dict.fromkeys(FILES[:5], 2.0)
    plan = plan_shards(FILES, weights, 0, 2)
    assert set(plan.owner) | plan.split == set(FILES)


def test_files_outside_the_plan_are_hash_split() -> None:
    plans = _plans(dict.fromkeys(FILES, 1.0))
    runs = [
        p.collects("other.py") and p.keeps("other.py", "other.py::t") for p in plans
    ]
    assert runs.count(True) == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [("", None), ("1/1", None), ("1/6", (0, 6)), ("6/6", (5, 6))],
)
def test_parse_shard(value: str, expected: tuple[int, int] | None) -> None:
    assert parse_shard(value) == expected


@pytest.mark.parametrize("value", ["0/6", "7/6", "x/6"])
def test_parse_shard_rejects_bad_values(value: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011  # message varies by cause
        parse_shard(value)


def test_recorded_weights_cover_the_current_test_files() -> None:
    """Stale weights only skew balance, but a big gap means it is time to refresh.

    Run `make shard-weights` when this fails.
    """
    files = set(discover_test_files())
    weights: dict[str, float] = load_weights()
    assert files, "no test files discovered"
    missing = files - set(weights)
    assert len(missing) <= len(files) // 4, sorted(missing)[:10]


def test_duration_parser_keeps_parametrize_ids_with_spaces() -> None:
    """Spaces in a parametrize ID must not drop the test's duration."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "update_shard_weights.py"
    spec = importlib.util.spec_from_file_location("update_shard_weights", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    lines = [
        "1.50s call     tests/unit_tests/test_x.py::test_a[import time; sleep(5)]",
        "0.25s setup    tests/unit_tests/test_x.py::test_a[import time; sleep(5)]",
        "0.10s call     tests/unit_tests/test_x.py::test_b",
        "(12 durations < 0.005s hidden.  Use -vv to show these durations.)",
    ]
    tests = module.parse_durations(lines)
    assert tests == {
        "tests/unit_tests/test_x.py::test_a[import time; sleep(5)]": 1.75,
        "tests/unit_tests/test_x.py::test_b": 0.10,
    }
    assert module.file_weights(tests) == {"test_x.py": 1.85}
