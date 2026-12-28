"""Split the unit tests across CI runners so each collects only its own files.

CI sets `PYTEST_SHARD=INDEX/TOTAL` on each test runner. Selecting tests after
collection (by a hash of the node ID) balances well, but then every xdist
worker on every runner imports and collects all ~10k tests before discarding
five sixths of them, which was ~40 s of each runner's ~105 s.

Instead, whole test files are assigned to shards up front, so a runner only
collects its own files. Files are packed by their recorded run time from
`shard_weights.json`. Run time per test varies widely between files (the TUI
tests are slow), so test counts balance poorly. A file too large for one
shard (today only `test_app.py`) is collected by every shard and split by
node-ID hash, as before.

Every test still runs on exactly one shard however stale the weights are: a
file missing from `shard_weights.json` gets the median weight, and a weight
only affects which shard a file lands on. Refresh the weights with
`make shard-weights` when the balance drifts.
"""

from __future__ import annotations

import json
import statistics
import zlib
from dataclasses import dataclass
from pathlib import Path

UNIT_TESTS_DIR = Path(__file__).resolve().parent
WEIGHTS_FILE = UNIT_TESTS_DIR / "shard_weights.json"
TEST_FILE_GLOBS = ("test_*.py", "*_test.py")


@dataclass(frozen=True)
class ShardPlan:
    """Which shard collects each test file."""

    index: int
    """This runner's shard, 0-based."""

    total: int
    owner: dict[str, int]
    """Test file (relative to `tests/unit_tests`) -> the one shard that runs it."""

    split: frozenset[str]
    """Files every shard collects, keeping only its hash share of their tests."""

    def collects(self, relative_path: str) -> bool:
        """Return whether this shard should collect the given test file."""
        owner = self.owner.get(relative_path)
        return owner is None or owner == self.index

    def keeps(self, relative_path: str, nodeid: str) -> bool:
        """Return whether this shard runs a collected test.

        Files outside the plan (not matched by `TEST_FILE_GLOBS`) are
        collected everywhere, so they are hash-split like `split` files.
        """
        if self.owner.get(relative_path) == self.index:
            return True
        return zlib.crc32(nodeid.encode()) % self.total == self.index


def parse_shard(value: str) -> tuple[int, int] | None:
    """Parse `INDEX/TOTAL` (1-based) into a 0-based index and total.

    Returns:
        `None` when sharding is off (unset or `1/1`).

    Raises:
        ValueError: If the value is not a valid `INDEX/TOTAL`.
    """
    if not value or value == "1/1":
        return None
    index, total = (int(part) for part in value.split("/"))
    if not 1 <= index <= total:
        msg = f"PYTEST_SHARD must be INDEX/TOTAL, 1 <= INDEX <= TOTAL; got {value!r}"
        raise ValueError(msg)
    return index - 1, total


def discover_test_files(root: Path = UNIT_TESTS_DIR) -> list[str]:
    """List test files under `root`, relative to it, in a stable order."""
    found = {
        path.relative_to(root).as_posix()
        for pattern in TEST_FILE_GLOBS
        for path in root.rglob(pattern)
        if "__pycache__" not in path.parts
    }
    return sorted(found)


def load_weights(path: Path = WEIGHTS_FILE) -> dict[str, float]:
    """Read recorded per-file run times; an absent file means no data."""
    if not path.exists():
        return {}
    return {
        str(k): float(v)
        for k, v in json.loads(path.read_text(encoding="utf-8")).items()
    }


def plan_shards(
    files: list[str], weights: dict[str, float], index: int, total: int
) -> ShardPlan:
    """Assign each file to one shard by greedy packing on its weight.

    Deterministic for the same inputs, so every xdist worker on a runner
    computes the same plan independently.

    Returns:
        The plan for shard `index` of `total`.
    """
    known = [weights[f] for f in files if f in weights]
    default = statistics.median(known) if known else 1.0
    weight = {f: weights.get(f, default) for f in files}
    budget = sum(weight.values()) / total
    # Larger than half a shard: packing it whole would leave one shard far
    # behind, so every shard takes a hash share of its tests instead.
    split = frozenset(f for f in files if weight[f] > budget / 2)
    loads = [sum(weight[f] for f in split) / total] * total
    owner: dict[str, int] = {}
    packed = sorted((f for f in files if f not in split), key=lambda f: (-weight[f], f))
    for f in packed:
        shard = min(range(total), key=lambda i: (loads[i], i))
        loads[shard] += weight[f]
        owner[f] = shard
    return ShardPlan(index=index, total=total, owner=owner, split=split)
