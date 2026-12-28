"""Harbor LangSmith plugin that also traces native CLI agents' model and tool calls.

Load with `--plugin deepagents_harbor.langsmith_plugin:LangSmithPlugin`. Agents that trace
themselves (deepagents via `langgraph`) are left alone. For other agents, each trial's ATIF
trajectory is replayed under its `agent-start` run with per-call `usage_metadata`, and the
stock plugin's trial-total usage run is skipped so LangSmith does not count tokens twice.

Per-attempt runs and linking only the kept attempt to its example come from
`harbor-langsmith` itself (0.4.2+).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from harbor.trial.hooks import TrialEvent
from harbor_langsmith.plugin import LangSmithPlugin as BaseLangSmithPlugin

from deepagents_harbor.atif_runs import Parent, batches, build_runs, load_trial_logs

if TYPE_CHECKING:
    from harbor.trial.hooks import TrialHookEvent

logger = logging.getLogger(__name__)

SELF_TRACED_AGENTS = frozenset({"langgraph"})


class LangSmithPlugin(BaseLangSmithPlugin):
    """Stock Harbor LangSmith plugin plus per-call runs from ATIF trajectories."""

    def __init__(self, **kwargs: str | bool | None) -> None:
        """Accept the base plugin's keyword arguments."""
        super().__init__(**kwargs)  # ty: ignore[invalid-argument-type]
        self._per_call_trials: set[str] = set()

    def _finish_trial(self, event: TrialHookEvent) -> None:
        name = event.config.trial_name
        if not self._self_traced(event):
            try:
                self._upload_calls(event)
            except Exception:  # noqa: BLE001  # tracing must never fail the trial
                logger.warning("ATIF upload failed for %s", event.trial_name, exc_info=True)
        try:
            super()._finish_trial(event)
        finally:
            self._per_call_trials.discard(name)

    def _emit_usage_run(
        self, event: TrialHookEvent, parent_run_id: str, usage_metadata: dict[str, Any]
    ) -> None:
        if self._self_traced(event) or event.config.trial_name in self._per_call_trials:
            return
        super()._emit_usage_run(event, parent_run_id, usage_metadata)

    @staticmethod
    def _self_traced(event: TrialHookEvent) -> bool:
        return event.config.agent.name in SELF_TRACED_AGENTS

    def _upload_calls(self, event: TrialHookEvent) -> None:
        """Post the trial's replayed runs; mark the trial if any carry token usage."""
        parent = self._agent_parent(event)
        trial_dir = event.config.trials_dir / event.config.trial_name
        logs = load_trial_logs(trial_dir, event.config.agent.model_name or "")
        if parent is None or logs is None:
            return
        runs = build_runs(logs, parent)
        for batch in batches(runs):
            self._request("POST", "/runs/batch", json={"post": batch}, ok_statuses={200, 202})
        if any("usage_metadata" in r["extra"]["metadata"] for r in runs):
            self._per_call_trials.add(event.config.trial_name)

    def _agent_parent(self, event: TrialHookEvent) -> Parent | None:
        """Locate the trial's `agent-start` run; read before the base plugin clears it."""
        name = event.config.trial_name
        root_id = self._run_ids.get(name)
        root_start = self._run_started_at.get(event.trial_name)
        agent_id = self._phase_run_ids.get((name, TrialEvent.AGENT_START))
        agent_start = self._phase_started_at.get((event.trial_name, TrialEvent.AGENT_START))
        if not (root_id and root_start and agent_id and agent_start and self._experiment_id):
            return None
        order = f"{self._dotted_segment(root_start, root_id)}.{self._dotted_segment(agent_start, agent_id)}"
        return Parent(agent_id, root_id, self._experiment_id, order, agent_start)
