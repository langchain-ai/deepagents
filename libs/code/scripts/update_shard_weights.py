"""Write `tests/unit_tests/shard_weights.json` from a pytest durations report.

Reads `pytest --durations=0 --durations-min=0` output on stdin, sums setup,
call, and teardown time per test file, and writes the per-file totals that
`tests/unit_tests/_sharding.py` packs CI shards by. Only relative sizes
matter, so a run on any machine works. Use `make shard-weights`.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

_DURATION = re.compile(r"^([0-9.]+)s (?:setup|call|teardown)\s+(\S+?)::")
_PREFIX = "tests/unit_tests/"
_OUTPUT = (
    Path(__file__).resolve().parents[1] / "tests" / "unit_tests" / "shard_weights.json"
)


def main() -> int:
    """Parse durations from stdin and write the weights file.

    Returns:
        Process exit code.
    """
    totals: dict[str, float] = defaultdict(float)
    for line in sys.stdin:
        match = _DURATION.match(line.strip())
        if match and match.group(2).startswith(_PREFIX):
            totals[match.group(2).removeprefix(_PREFIX)] += float(match.group(1))
    if not totals:
        print(
            "no durations found on stdin; pass pytest --durations=0 --durations-min=0",
            file=sys.stderr,
        )
        return 1
    weights = {path: round(seconds, 2) for path, seconds in sorted(totals.items())}
    _OUTPUT.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(weights)} file weights to {_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
