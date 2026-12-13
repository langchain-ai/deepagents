"""Deterministic program analysis, reconciliation, and evidence retrieval tasks."""


def archive(events: dict[int, str]) -> dict[str, str]:
    """Scatter evidence across four chronological shards with plausible distractors."""
    return {
        f"/tmp/archive-{part}.log": "".join(
            f"{i:05} {events.get(i, f'INFO job={i % 73} latency={i % 997}')}\n"
            for i in range(part * 4000, (part + 1) * 4000)
        )
        for part in range(4)
    }


CASES = {
    "code-retry": (
        "For /tmp/retry.py, compare wait(n) with min(2**n, 60) for integers 0 through 12 inclusive. Report first failing n as first, count of mismatches as count, and actual sum over all inputs as total.",
        {"/tmp/retry.py": "def wait(n):\n    return 2**n if n <= 6 else 60\n"},
        {"first": 6, "count": 1, "total": 487},
    ),
    "code-rounding": (
        "For every integer cents from 0 through 1000 inclusive compare /tmp/tax.py with 5% rounded to nearest cent, halves up. Report first mismatch as first, mismatch count as count and total undercharge as loss.",
        {"/tmp/tax.py": "def tax(cents):\n    return round(cents / 20)\n"},
        {"first": 10, "count": 25, "loss": 25},
    ),
    "code-cache": (
        "Replay /tmp/access through /tmp/cache.py from empty state. Compare with a capacity-three LRU that refreshes on hits. Report actual and ideal hit counts as actual and ideal and first differing hit decision as first (one-based).",
        {
            "/tmp/access": "a b c a d a b c d a\n",
            "/tmp/cache.py": "def hit(keys,k):\n    if k in keys: return True\n    keys.append(k)\n    if len(keys)>3: keys.pop(0)\n    return False\n",
        },
        {"actual": 1, "ideal": 2, "first": 6},
    ),
    "code-range": (
        "Compare /tmp/ranges.py with the union of half-open intervals in /tmp/spans. Report computed length as actual, correct length as ideal, and number of distinct integer points counted more than once by the function as repeated.",
        {
            "/tmp/ranges.py": "def length(spans):\n    return sum(b-a for a,b in spans)\n",
            "/tmp/spans": "0 10\n2 5\n4 12\n12 14\n18 22\n20 21\n",
        },
        {"actual": 28, "ideal": 18, "repeated": 9},
    ),
    "data-ledger": (
        "In /tmp/ledger.csv retain the highest revision per transaction, ignore voids, subtract refunds and sum integer cents per shop. Preserve shop IDs including leading zeros.",
        {
            "/tmp/ledger.csv": "id,rev,shop,type,cents\na,10,01,sale,70\na,9,01,sale,200\nb,1,1,sale,90\nc,1,01,refund,12\nd,2,1,void,40\nd,1,1,sale,40\ne,1,1,refund,11\n"
        },
        {"01": 58, "1": 79},
    ),
    "data-rates": (
        "Join /tmp/usage to /tmp/rates (both whitespace-separated day, account, value). Multiply units by latest applicable account rate on or before each day. Report totals by account and number of unmatched rows as missing.",
        {
            "/tmp/usage": "11 a 4\n1 b 7\n3 a 8\n10 a 2\n5 b 9\n",
            "/tmp/rates": "10 a 5\n2 a 3\n4 b 6\n12 a 1\n",
        },
        {"a": 54, "b": 54, "missing": 1},
    ),
    "data-sessions": (
        "In /tmp/activity deduplicate user-minute pairs. Per user start a new session only after a gap strictly greater than 30 minutes. Report total sessions as sessions and sum of last minus first minute across sessions as duration.",
        {"/tmp/activity": "a 61\nb 15\na 30\na 0\nb 45\na 30\na 77\nb 76\nb 80\n"},
        {"sessions": 4, "duration": 80},
    ),
    "data-inventory": (
        "Start with /tmp/stock (warehouse quantity). Process /tmp/transfers (source destination quantity) in file order. Reject an entire transfer if insufficient stock. Report final quantities by warehouse and rejected count as rejected.",
        {
            "/tmp/stock": "a 12\nb 3\nc 0\n",
            "/tmp/transfers": "a b 10\nb c 14\nb c 13\nc a 5\na b 8\nc b 2\n",
        },
        {"a": 7, "b": 2, "c": 6, "rejected": 2},
    ),
    "evidence-recovery": (
        "Find the first FAIL for the release selected by SELECT. Report its line ID as fail and the line ID of the next PASS for the same release and shard as recovery.",
        archive(
            {
                4: "SELECT release=72",
                300: "FAIL 71 west",
                3999: "FAIL 72 east",
                4000: "PASS 72 west",
                9200: "PASS 71 east",
                15555: "PASS 72 east",
            }
        ),
        {"fail": 3999, "recovery": 15555},
    ),
    "evidence-chain": (
        "Follow ROOT through all LINK source destination records to its terminal node. Report terminal node as node, edge count as hops and terminal VALUE as value. Records may arrive out of order.",
        archive(
            {
                10: "LINK 18 29",
                800: "VALUE 29 317",
                4001: "LINK 12 18",
                9999: "ROOT 41",
                12300: "LINK 41 12",
                15900: "VALUE 18 211",
            }
        ),
        {"node": 29, "hops": 3, "value": 317},
    ),
    "evidence-replay": (
        "Process SET key value and ADD key delta in line ID order, starting at zero. Ignore any record whose line ID a CANCEL names. Report final values for x and y.",
        archive(
            {
                3: "SET x 18",
                400: "ADD y 16",
                4010: "SET x 200",
                6700: "ADD x -5",
                10000: "ADD y 11",
                12100: "CANCEL 4010",
                14444: "CANCEL 400",
                15999: "ADD x 2",
            }
        ),
        {"x": 15, "y": 11},
    ),
    "evidence-window": (
        "Between OPEN and CLOSE for batch 7 only, find the INFO record for job=22 with greatest latency. Break ties by earliest line ID. Report id, latency and matching record count as count.",
        archive({100: "OPEN 8", 3950: "OPEN 7", 4100: "CLOSE 8", 13400: "CLOSE 7"}),
        {"id": 12943, "latency": 979, "count": 130},
    ),
}
