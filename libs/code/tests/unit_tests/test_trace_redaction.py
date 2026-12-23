"""Tests for cached LangSmith secret redaction."""

from __future__ import annotations

import copy
import random
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest
from langsmith.anonymizer import (
    DEFAULT_SECRET_RULES,
    create_anonymizer,
    create_secret_anonymizer,
)
from langsmith.secret import LangSmithSecret

from deepagents_code._trace_redaction import (
    CachingRuleProcessor,
    create_cached_secret_anonymizer,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_SECRET = "sk-ant-" + "A" * 40
_ASSIGNMENT = f"export API_KEY={_SECRET}"

_TWICE_MASKED = "token=a://:&@"
"""Masks to one string, and that string masks to another."""

_PAST_LIMIT = 30
"""Nesting levels to build; more than the anonymizer enters."""


class _Items(list[Any]):  # noqa: FURB189  # the walk tests `isinstance(..., list)`
    """A `list` subclass."""


class _Text(str):  # noqa: FURB189  # the walk tests `isinstance(..., str)`
    """A `str` subclass that is not a `LangSmithSecret`."""

    __slots__ = ()


def _payload(turn: int) -> dict[str, object]:
    """Build a traced-run payload whose history grows by one turn per call."""
    messages: list[object] = [{"role": "system", "content": "You are helpful."}]
    for i in range(turn):
        user = {"role": "user", "content": f"step {i}: export API_KEY={_SECRET}"}
        command = f"curl -H 'Authorization: Bearer {_SECRET}'"
        assistant = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Done."}],
            "tool_calls": [{"args": {"cmd": command}}],
        }
        tool = {"role": "tool", "content": "plain output " * 20}
        messages.extend([user, assistant, tool])
    return {"messages": messages, "nested": {"a": [{"b": [[f"token={_SECRET}"]]}]}}


def _assert_matches_stock(anonymize: Callable[[Any], Any]) -> None:
    stock = create_secret_anonymizer()
    for turn in (1, 2, 3, 3, 5):
        expected = stock(copy.deepcopy(_payload(turn)))
        actual = anonymize(copy.deepcopy(_payload(turn)))
        assert actual == expected
        assert _SECRET not in str(actual)


def _typed(value: object) -> object:
    """Describe `value` with exact types, so a masked secret is not a `str`."""
    if isinstance(value, dict):
        return type(value), [(key, _typed(item)) for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return type(value), [_typed(item) for item in value]
    return type(value), value


def _assert_same_as_stock(
    build: Callable[[], Any],
    anonymize: Callable[[Any], Any],
    stock: Callable[[Any], Any],
) -> object:
    """Check that both anonymizers return and mutate a fresh payload alike.

    Returns:
        The payload as dcode's anonymizer returned it.
    """
    expected_input, actual_input = build(), build()
    expected, actual = stock(expected_input), anonymize(actual_input)
    assert _typed(actual) == _typed(expected)
    assert _typed(actual_input) == _typed(expected_input)
    assert (actual is actual_input) == (expected is expected_input)
    return actual


def _nest(leaf: object, depth: int, kind: str) -> object:
    """Wrap `leaf` in `depth` containers."""
    value = leaf
    for level in range(depth):
        as_list = kind == "list" or (kind == "mixed" and level % 2 == 0)
        value = [value] if as_list else {"key": value}
    return value


def _ladder() -> dict[str, Any]:
    """Put secrets in dict values and list items at every nesting level."""
    node: dict[str, Any] = {"text": _ASSIGNMENT}
    for level in range(_PAST_LIMIT):
        items = [f"level {level} token={_SECRET}", level, None, {"text": _ASSIGNMENT}]
        node = {"text": _ASSIGNMENT, "items": items, "next": node}
    return node


def _leaves() -> dict[Any, Any]:
    """Mix every kind of leaf and container around the same secret."""
    return {
        _ASSIGNMENT: "a key is never masked",
        7: _ASSIGNMENT,
        "tuple": (_ASSIGNMENT, [_ASSIGNMENT], {"key": _ASSIGNMENT}),
        "set": {_ASSIGNMENT},
        "frozenset": frozenset({_ASSIGNMENT}),
        "bytes": _ASSIGNMENT.encode(),
        "scalars": [None, 1, 1.5, True, _ASSIGNMENT],
        "marked": LangSmithSecret(_ASSIGNMENT),
        "marked_items": [LangSmithSecret(_ASSIGNMENT), _ASSIGNMENT],
        "empty": {"dict": {}, "list": [], "str": "", "tuple": ()},
        "ordered": OrderedDict(key=_ASSIGNMENT),
        "default": defaultdict(list, key=[_ASSIGNMENT]),
        "list_subclass": _Items([_ASSIGNMENT, {"key": _ASSIGNMENT}]),
        "str_subclass": [_Text(_ASSIGNMENT), _Text("plain")],
        "repeated": [_ASSIGNMENT, _ASSIGNMENT, "plain", "plain"],
    }


def _shared() -> dict[str, Any]:
    """Reach one list by three paths."""
    shared = [_TWICE_MASKED, {"key": f"Bearer {_SECRET}"}]
    return {"first": shared, "second": [shared, shared]}


def _random_leaf(rng: random.Random) -> object:
    plain = f"plain {rng.randrange(6)}"
    choices = (
        _ASSIGNMENT,
        f"{plain} Bearer {_SECRET}",
        _TWICE_MASKED,
        plain,
        "",
        LangSmithSecret(_ASSIGNMENT),
        _Text(_ASSIGNMENT),
        (_ASSIGNMENT, plain),
        rng.randrange(100),
        None,
        1.5,
        True,
    )
    return rng.choice(choices)


def _random_tree(rng: random.Random, depth: int) -> object:
    """Nest containers at random around one branch `depth` levels deep."""
    if depth == 0:
        return _random_leaf(rng)
    children = [_random_tree(rng, depth - 1)]
    for _ in range(rng.randrange(4)):
        shallow = rng.randrange(min(depth, 4))
        children.append(_random_tree(rng, shallow))
    rng.shuffle(children)
    kind = rng.choice(("dict", "dict", "list", "list", "items", "tuple"))
    if kind == "dict":
        return {f"key {index}": child for index, child in enumerate(children)}
    return {"list": list, "items": _Items, "tuple": tuple}[kind](children)


def test_cached_output_matches_stock_anonymizer() -> None:
    """Repeated and growing payloads redact exactly like the stock anonymizer."""
    _assert_matches_stock(create_cached_secret_anonymizer())


@pytest.mark.parametrize("walker", ["dcode", "langsmith"])
@pytest.mark.parametrize(
    ("max_entries", "max_chars"),
    [(1, 1_000_000), (1_000, 20), (2, 50)],
)
def test_cache_bounds_do_not_change_output(
    walker: str, max_entries: int, max_chars: int
) -> None:
    """Eviction and oversized strings still produce identical redaction."""
    processor = CachingRuleProcessor(
        list(DEFAULT_SECRET_RULES),
        max_entries=max_entries,
        max_chars=max_chars,
    )
    if walker == "dcode":
        _assert_matches_stock(processor.anonymize)
    else:
        _assert_matches_stock(create_anonymizer(processor, max_depth=24))


@pytest.mark.parametrize("kind", ["dict", "list", "mixed"])
def test_depth_limit_matches_stock_anonymizer(kind: str) -> None:
    """A secret is masked at exactly the nesting levels the stock walk reaches."""
    anonymize = create_cached_secret_anonymizer()
    stock = create_secret_anonymizer()
    masked = []
    for depth in range(_PAST_LIMIT):
        actual = _assert_same_as_stock(
            lambda depth=depth: _nest(_ASSIGNMENT, depth, kind), anonymize, stock
        )
        masked.append(_SECRET not in str(actual))
    # The fixtures must straddle the limit, or the comparison proves nothing.
    assert masked[0]
    assert not masked[-1]
    assert masked == sorted(masked, reverse=True)


@pytest.mark.parametrize(
    "build",
    [
        _ladder,
        _leaves,
        _shared,
        lambda: _nest(_leaves(), 23, "mixed"),
        lambda: _nest(_leaves(), 24, "mixed"),
        lambda: _ASSIGNMENT,
        lambda: "plain",
        lambda: "",
        lambda: LangSmithSecret(_ASSIGNMENT),
        lambda: _Text(_ASSIGNMENT),
        lambda: (_ASSIGNMENT, [_ASSIGNMENT]),
        lambda: None,
        lambda: 7,
        dict,
        list,
    ],
)
def test_shapes_match_stock_anonymizer(build: Callable[[], Any]) -> None:
    """Every container and leaf type is treated as the stock anonymizer does."""
    anonymize = create_cached_secret_anonymizer()
    stock = create_secret_anonymizer()
    # The second round answers from the cache.
    for _ in range(2):
        _assert_same_as_stock(build, anonymize, stock)


def test_marked_secret_keeps_its_type() -> None:
    """A `LangSmithSecret` stays one, so LangSmith still masks it on upload."""
    anonymize = create_cached_secret_anonymizer()
    payload = anonymize({"key": LangSmithSecret(_ASSIGNMENT), "plain": _ASSIGNMENT})
    assert type(payload["key"]) is LangSmithSecret
    assert _SECRET not in payload["plain"]


@pytest.mark.parametrize(("max_entries", "max_chars"), [(50_000, 1 << 24), (3, 200)])
def test_random_payloads_match_stock_anonymizer(
    max_entries: int, max_chars: int
) -> None:
    """Seeded random nesting, deeper than the limit, redacts like the stock walk."""
    processor = CachingRuleProcessor(
        list(DEFAULT_SECRET_RULES),
        max_entries=max_entries,
        max_chars=max_chars,
    )
    stock = create_secret_anonymizer()
    for seed in range(150):
        depth = seed % _PAST_LIMIT
        _assert_same_as_stock(
            lambda seed=seed, depth=depth: _random_tree(random.Random(seed), depth),
            processor.anonymize,
            stock,
        )


def test_concurrent_calls_match_stock_anonymizer() -> None:
    """Calls from several threads share one small cache without changing output."""
    processor = CachingRuleProcessor(list(DEFAULT_SECRET_RULES), max_entries=4)
    expected = create_secret_anonymizer()(_payload(5))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: processor.anonymize(_payload(5)), range(40)))
    assert all(result == expected for result in results)
