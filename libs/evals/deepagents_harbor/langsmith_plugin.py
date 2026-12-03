"""Harbor LangSmith plugin that also traces native CLI agents' model and tool calls.

Load with `--plugin deepagents_harbor.langsmith_plugin:LangSmithPlugin`. Agents that trace
themselves (deepagents via `langgraph`) are left alone. For other agents, each trial's ATIF
trajectory is replayed under its `agent-start` run with per-call `usage_metadata`, and the
stock plugin's trial-total usage run is skipped so LangSmith does not count tokens twice.

Each attempt of a trial gets its own run tree. Only the attempt Harbor keeps is linked to
the task's dataset example; an attempt Harbor is about to retry stays unlinked, so it is
visible in the experiment without counting as a repetition.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from harbor.models.job.config import RetryConfig
from harbor.trial.hooks import TrialEvent
from harbor_langsmith.plugin import LangSmithPlugin as BaseLangSmithPlugin

from deepagents_harbor.atif_runs import Parent, batches, build_runs, load_trial_logs

if TYPE_CHECKING:
    import requests
    from harbor.job import Job
    from harbor.models.job.result import JobResult
    from harbor.trial.hooks import TrialHookEvent

logger = logging.getLogger(__name__)

SELF_TRACED_AGENTS = frozenset({"langgraph"})


class LangSmithPlugin(BaseLangSmithPlugin):
    """Stock Harbor LangSmith plugin plus per-call runs from ATIF trajectories."""

    def __init__(self, **kwargs: str | bool | None) -> None:
        """Accept the base plugin's keyword arguments."""
        super().__init__(**kwargs)  # ty: ignore[invalid-argument-type]
        self._per_call_trials: set[str] = set()
        self._attempts: dict[str, int] = {}
        self._retry = RetryConfig()
        self._links: dict[str, str] = {}
        self._finals: dict[str, list[str]] = {}

    async def on_job_start(self, job: Job) -> None:
        """Keep the job's retry policy so each attempt's outcome can be predicted."""
        self._retry = job.config.retry
        await super().on_job_start(job)

    async def on_job_end(self, job_result: JobResult) -> None:
        """Warn when the attempts linked to examples differ from the ones Harbor kept."""
        kept = {r.trial_name: str(r.id) for r in job_result.trial_results}
        off = sorted(n for n, ids in self._finals.items() if n in kept and ids != [kept[n]])
        if off:
            msg = "LangSmith example links differ from Harbor's kept attempts for %s; check `_will_retry`"
            logger.warning(msg, ", ".join(off))
        await super().on_job_end(job_result)

    def _handle_event_sync(self, event: TrialHookEvent) -> None:
        if event.event == TrialEvent.START:
            name = event.config.trial_name
            self._attempts[name] = self._attempts.get(name, -1) + 1
        super()._handle_event_sync(event)

    def _stable_uuid(self, *parts: object) -> str:
        """Scope a trial's run ids to its attempt; the first attempt keeps the stock ids."""
        match parts:
            case (job_id, "trial", name, *rest) if attempt := self._attempts.get(str(name)):
                return super()._stable_uuid(job_id, "trial", name, "attempt", attempt, *rest)
        return super()._stable_uuid(*parts)

    def _create_root_run(self, event: TrialHookEvent) -> None:
        """Create the trial run without its example link, which `_finish_trial` adds."""
        name = event.config.trial_name
        run_id = self._stable_uuid(event.config.job_id, "trial", name)
        self._run_ids[name] = run_id
        self._run_started_at[event.trial_name] = event.timestamp
        metadata = {**self._trial_metadata(event), "harbor_attempt": self._attempts.get(name, 0)}
        payload = {
            "id": run_id,
            "name": name,
            "run_type": "chain",
            "inputs": self._root_inputs(event),
            "start_time": self._format_time(event.timestamp),
            "session_id": self._experiment_id,
            "tags": ["harbor", "harbor-trial"],
            "extra": {"metadata": metadata},
        }
        self._request("POST", "/runs", json=payload, ok_statuses={200, 201, 409})

    def _root_inputs(self, event: TrialHookEvent) -> dict[str, Any]:
        return {
            "task_name": event.task_name,
            "instruction": self._read_instruction(event.config.task),
            "task_id": event.config.task.get_task_id().model_dump(mode="json"),
            "trial_name": event.config.trial_name,
            "agent": event.config.agent.name or event.config.agent.import_path,
            "model": event.config.agent.model_name,
        }

    def _finish_trial(self, event: TrialHookEvent) -> None:
        name = event.config.trial_name
        if not self._self_traced(event):
            try:
                self._upload_calls(event)
            except Exception:  # noqa: BLE001  # tracing must never fail the trial
                logger.warning("ATIF upload failed for %s", event.trial_name, exc_info=True)
        final = not self._will_retry(event)
        finals = self._finals.setdefault(name, [])
        if final:
            finals.append(str(event.trial_id))
        run_id = self._run_ids.get(name)
        try:
            if final and run_id and (example_id := self._example_id(event)):
                self._links[run_id] = example_id
            super()._finish_trial(event)
        finally:
            self._per_call_trials.discard(name)
            self._links.pop(run_id or "", None)
            if final:
                self._attempts.pop(name, None)

    def _will_retry(self, event: TrialHookEvent) -> bool:
        """Mirror Harbor's `TrialQueue` retry decision, which runs after this hook."""
        if event.event != TrialEvent.END:
            return False
        errors = event.result.recorded_exceptions()
        attempt = self._attempts.get(event.config.trial_name, 0)
        retryable = all(self._retry.is_retryable(e.exception_type) for e in errors)
        return bool(errors) and retryable and attempt < self._retry.max_retries

    def _example_id(self, event: TrialHookEvent) -> str | None:
        return self._example_ids.get(event.task_name) or self._example_ids.get(
            event.task_name.split("/")[-1]
        )

    def _request(
        self, method: str, path: str, *, ok_statuses: set[int], **kwargs: Any
    ) -> requests.Response:
        """Link the kept attempt to its example in the same PATCH that closes its run.

        A separate PATCH would complete the run first, and LangSmith would then reject
        the closing PATCH with the trial's outputs.
        """
        if method == "PATCH" and (link := self._links.pop(path.removeprefix("/runs/"), None)):
            kwargs["json"] = {**kwargs["json"], "reference_example_id": link}
        return super()._request(method, path, ok_statuses=ok_statuses, **kwargs)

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
