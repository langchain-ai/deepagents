#!/usr/bin/env python3
"""Upload Harbor ATIF trajectories as LangSmith runs under each trial's `agent-start` run.

Backfills trials whose job ran with the stock `langsmith` plugin. New jobs get these runs
from `deepagents_harbor.langsmith_plugin` instead. LangSmith rejects runs that start more
than 24 hours ago.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client
from langsmith.utils import LangSmithNotFoundError

from deepagents_harbor.atif_runs import Parent, build_runs, load_trial_logs, stable_id

load_dotenv()


def wait_for_run(client: Client, run_id: str, attempts: int = 10) -> None:
    """Block until `run_id` is readable, since batch ingest logs failures instead of raising."""
    for _ in range(attempts):
        try:
            client.read_run(run_id)
        except LangSmithNotFoundError:
            time.sleep(2)
        else:
            return
    msg = f"run {run_id} never appeared; ingest likely failed"
    raise RuntimeError(msg)


def upload(client: Client, trial_dir: Path, *, dry_run: bool) -> tuple[str, int]:
    """Replay one trial under its existing `agent-start` run; return its name and run count."""
    config = json.loads((trial_dir / "config.json").read_text())
    name = config["trial_name"]
    logs = load_trial_logs(trial_dir, config["agent"]["model_name"])
    if logs is None:
        return name, 0
    agent_start = client.read_run(
        stable_id(config["job_id"], "trial", name, "phase", "agent-start")
    )
    parent = Parent(
        str(agent_start.id),
        str(agent_start.trace_id),
        str(agent_start.session_id),
        agent_start.dotted_order,
        agent_start.start_time,
    )
    runs = build_runs(logs, parent)
    if runs and not dry_run:
        client.batch_ingest_runs(create=runs)
        client.flush()
        wait_for_run(client, runs[-1]["id"])
    return name, len(runs)


def main() -> int:
    """Upload every trial found under the given paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="trial dirs or dirs containing them")
    parser.add_argument("--dry-run", action="store_true", help="build runs without uploading")
    args = parser.parse_args()
    trial_dirs = sorted(
        {p.parent.parent for root in args.paths for p in root.rglob("agent/trajectory.json")}
    )
    client = Client()
    for trial_dir in trial_dirs:
        name, count = upload(client, trial_dir, dry_run=args.dry_run)
        print(f"{name}: {count} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
