"""Write `tests/unit_tests/shard_weights.json` from a pytest durations report.

Reads `pytest --durations=0 --durations-min=0` output on stdin, sums setup,
call, and teardown time per test file, and writes the per-file totals that
`tests/unit_tests/_sharding.py` packs CI shards by. Only relative sizes
matter, but record on a CI runner: subprocess-heavy tests run much slower
there than on a laptop. Use `make shard-weights` locally, or let the weekly
`refresh_shard_weights.yml` workflow do it.

With `--min-improvement PCT`, the file is only rewritten when the fresh
weights would cut the slowest shard by at least PCT percent compared with
the current weights, judged against the same fresh durations. The decision
is printed as `changed=` and `summary=` lines for `$GITHUB_OUTPUT`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# The node ID runs to the end of the line: parametrize IDs can contain spaces.
_DURATION = re.compile(r"^([0-9.]+)s (?:setup|call|teardown)\s+(\S+::.+)$")
_PREFIX = "tests/unit_tests/"
_ROOT = Path(__file__).resolve().parents[1]
_OUTPUT = _ROOT / "tests" / "unit_tests" / "shard_weights.json"


def parse_durations(lines: list[str]) -> dict[str, float]:
    """Sum durations per test node ID (relative to the package root).

    Returns:
        Seconds per node ID, for unit tests only.
    """
    tests: dict[str, float] = defaultdict(float)
    for line in lines:
        match = _DURATION.match(line.strip())
        if match and match.group(2).startswith(_PREFIX):
            tests[match.group(2)] += float(match.group(1))
    return dict(tests)


def file_weights(tests: dict[str, float]) -> dict[str, float]:
    """Total seconds per test file, keyed relative to `tests/unit_tests`.

    Returns:
        Rounded per-file weights in path order.
    """
    totals: dict[str, float] = defaultdict(float)
    for nodeid, seconds in tests.items():
        totals[nodeid.split("::", 1)[0].removeprefix(_PREFIX)] += seconds
    return {path: round(seconds, 2) for path, seconds in sorted(totals.items())}


def slowest_shard(
    tests: dict[str, float], weights: dict[str, float], total: int
) -> float:
    """Predict the slowest shard's test seconds if planned with `weights`.

    Returns:
        The largest per-shard sum of `tests` durations.
    """
    sys.path.insert(0, str(_ROOT / "tests"))
    # The planner lives with the tests it shards; this script is its only
    # other caller.
    from unit_tests._sharding import (  # noqa: PLC2701  # ty: ignore[unresolved-import]  # resolved via sys.path above
        discover_test_files,
        plan_shards,
    )

    files = discover_test_files()
    plans = [plan_shards(files, weights, index, total) for index in range(total)]
    loads = [0.0] * total
    for nodeid, seconds in tests.items():
        relative = nodeid.split("::", 1)[0].removeprefix(_PREFIX)
        for index, plan in enumerate(plans):
            if plan.collects(relative) and plan.keeps(relative, nodeid):
                loads[index] += seconds
    return max(loads)


def main(argv: list[str] | None = None) -> int:
    """Parse durations from stdin and write the weights file.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shards", type=int, default=6, help="CI shard count")
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=None,
        help="only rewrite when the slowest shard improves by this percent",
    )
    args = parser.parse_args(argv)

    tests = parse_durations(sys.stdin.readlines())
    if not tests:
        print(
            "no durations found on stdin; pass pytest --durations=0 --durations-min=0",
            file=sys.stderr,
        )
        return 1
    weights = file_weights(tests)

    if args.min_improvement is not None:
        current = (
            json.loads(_OUTPUT.read_text(encoding="utf-8")) if _OUTPUT.exists() else {}
        )
        before = slowest_shard(tests, current, args.shards)
        after = slowest_shard(tests, weights, args.shards)
        gain = 100 * (before - after) / before if before else 0.0
        summary = (
            f"slowest of {args.shards} shards: {before:.0f}s of tests with current "
            f"weights, {after:.0f}s with fresh ones ({gain:.0f}% better)"
        )
        print(summary, file=sys.stderr)
        if gain < args.min_improvement:
            print("changed=false")
            print(f"summary={summary}")
            return 0
        print("changed=true")
        print(f"summary={summary}")

    _OUTPUT.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(weights)} file weights to {_OUTPUT}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
